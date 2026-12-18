import io
import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import Mock, patch

from PIL import Image

import grid
from serving import collect_sources as ims
from serving.source_store import SourceStore


def png(mode):
    image = Image.new(mode, (940, 940))
    if mode == "P":
        image.putpalette([0, 0, 0, 1, 101, 239])
    stream = io.BytesIO()
    image.save(stream, format="PNG", transparency=0)
    return stream.getvalue()


class RadarRecoveryTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "sources"
        self.store = SourceStore(self.root)
        self.path = self.root.parent / "grid.json"
        self.slot = datetime(2026, 12, 18, 6, 40, tzinfo=UTC)
        self.issue = int(self.slot.timestamp())
        self.now = self.issue + 5
        self.schedule = [(int(t.timestamp()), path) for t, path in grid.live.frame_schedule(self.slot)]
        self.stamp, self.url = self.schedule[-1]
        self.dry = png("P")
        self.gray = png("L")

    def fetch(self, get, *, deadline=None):
        return ims.radar_frame(self.root, self.stamp, self.url, get, lambda: self.now,
                               self.now + 50 if deadline is None else deadline)

    def test_rejected_scan_and_correction_on_next_tick(self):
        with self.assertRaisesRegex(grid.live.RadarUnavailable, "Invalid IMS radar for .*Unknown radar product"):
            grid.live.decode_frame(io.BytesIO(self.gray), self.url)
        calls = []

        def get(url, timeout):
            calls.append(url)
            if url.endswith(self.url) and self.now < self.issue + 60:
                return self.gray, {}
            return self.dry, {}

        with (patch.object(grid, "datetime") as clock, patch.object(ims, "download", get),
              patch.object(ims.time, "time", side_effect=lambda: self.now)):
            clock.now.return_value = self.slot + timedelta(seconds=5)
            self.assertEqual(grid.refresh(self.path), self.issue - 300)
            self.assertEqual(len(calls), 5)
            self.assertEqual(grid.refresh(self.path), self.issue - 300)
            self.assertEqual(len(calls), 5)
            self.now += 60
            clock.now.return_value += timedelta(minutes=1)
            self.assertEqual(grid.refresh(self.path), self.issue)
            self.assertEqual(len(calls), 6)
            self.assertEqual(calls[-1], ims.IMS + self.url)
            snapshot = self.path.read_bytes()
            self.assertEqual(grid.refresh(self.path), self.issue)
            self.assertEqual(self.path.read_bytes(), snapshot)
            self.assertEqual(len(calls), 6)
            self.assertEqual(self.store.rows("radar", 0, self.issue, self.now), [])

    def test_truncated_or_damaged_final_png_checksum_cannot_block_correction(self):
        for broken in [self.dry[:-n] for n in range(1, 5)] + [self.dry[:-1] + b"X"]:
            with self.assertRaisesRegex(ims.DataUnavailable, "incomplete PNG"):
                ims.verified_radar(broken, self.stamp)
        get = Mock(side_effect=[(self.dry[:-4], {}), (self.dry, {})])
        with self.assertRaises(ims.DataUnavailable):
            self.fetch(get)
        self.now += 60
        self.assertEqual(self.fetch(get), self.dry)
        self.assertEqual(get.call_count, 2)

    def test_shared_attempt_after_timeout_corruption_and_rate_limit(self):
        get = Mock(side_effect=[TimeoutError(), (b"corrupt", {}), ims.ProviderError(429, self.now + 300),
                                (self.dry, {})])
        with self.assertRaisesRegex(ims.Deferred, "deadline"):
            self.fetch(get, deadline=self.now)
        for reason in ("transport failure", "Invalid IMS radar"):
            with self.assertRaisesRegex(ims.DataUnavailable, reason):
                self.fetch(get)
            with self.assertRaisesRegex(ims.Deferred, "retry due"):
                self.fetch(get)
            self.now += 60
        with self.assertRaises(ims.ProviderError):
            self.fetch(get)
        self.store.extend_cooldown("provider:ims.gov.il", self.now + 90, "shorter")
        self.now += 120
        with self.assertRaisesRegex(ims.Deferred, "provider cooldown"):
            self.fetch(get)
        self.now += 60
        with ThreadPoolExecutor(3) as pool:
            results = list(pool.map(self.fetch, [get] * 3))
        self.assertEqual(results, [self.dry] * 3)
        self.assertEqual(get.call_count, 4)
        self.assertTrue(all(call.kwargs["timeout"] == 12 for call in get.call_args_list))

    def test_collector_repairs_valid_digest_with_invalid_payload_without_backdating(self):
        frames = []
        for stamp, path in self.schedule:
            frames.append(dict(forecast_time=datetime.fromtimestamp(stamp, ims.ISRAEL).strftime("%F %T"),
                               type="IMSRadar4GIS", file_name=path))
        listing = json.dumps({"data": {"types": {"IMSRadar": frames}}}).encode()
        self.store.tile("radar", "ims", self.stamp, self.gray, received=self.issue)
        calls = []

        def get(url, timeout=15):
            calls.append(url)
            if url.endswith("radar_satellite"):
                return listing, {}
            if url.endswith(self.url) and self.now < self.issue + 60:
                raise TimeoutError()
            return self.dry, {}

        with patch.object(ims.time, "time", side_effect=lambda: self.now):
            def tick():
                return ims.run_tick(self.root, ["radar"], get=get, clock=lambda: self.now)
            self.assertEqual(tick(), 1)
            self.assertEqual(len(calls), 5)
            self.assertEqual(len(self.store.rows("radar", 0, self.issue, self.now)), 4)
            self.now += 60
            self.assertEqual(tick(), 0)
            self.assertEqual(calls[5:], [ims.IMS + "/he/radar_satellite", ims.IMS + self.url])
            with self.assertRaisesRegex(grid.live.RadarUnavailable, "Missing cached IMS radar"):
                grid.live.cached_frames(self.store, self.slot)
            stamp = self.stamp
            original, = self.store.radar_tiles([stamp], self.issue)
            repaired, = self.store.radar_tiles([stamp], self.now)
            self.assertEqual(original[0].read_bytes(), self.gray)
            self.assertEqual(repaired[0].read_bytes(), self.dry)

    def test_corrupt_newest_candidate_does_not_block_complete_prior_issue(self):
        for stamp in range(self.issue - 1800, self.stamp + 1, 300):
            self.store.tile("radar", "ims", stamp, self.dry, received=self.issue - 300)
        digest = self.store.tile("radar", "ims", self.stamp, self.gray, received=self.issue)
        self.store.tile_path(digest).write_bytes(b"broken")
        with patch.object(grid, "datetime") as clock, patch.object(grid.time, "time", return_value=self.now):
            clock.now.return_value = self.slot
            self.assertEqual(grid.refresh(self.path, self.root), self.issue - 300)
            self.assertIsNone(self.store.get_issue("grid", self.issue))
