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

    def test_last_tick_correction_can_use_later_scans_from_a_partial_quartet(self):
        oldest = self.schedule[0][1]
        calls = []

        def get(url, timeout):
            calls.append(url)
            if url.endswith(oldest) and self.now < self.issue + 240:
                raise ims.ProviderError(404)
            if url.endswith(self.url) and self.now >= self.issue + 240:
                raise TimeoutError()
            return self.dry, {}

        previous = {"issue_time": self.issue - 300, "model": grid.MODEL,
                    "station_rate": [[.1, .2, .3, .4]] * 2, "coast_motion": [.1, .2, .3]}
        grid.write_snapshot(self.path, previous)
        with (patch.object(grid, "datetime") as clock, patch.object(ims, "download", get),
              patch.object(grid.time, "time", side_effect=lambda: self.now)):
            self.now = self.issue + 185
            clock.now.return_value = datetime.fromtimestamp(self.now, UTC)
            self.assertEqual(grid.refresh(self.path), self.issue - 300)
            self.assertEqual(json.loads(self.path.read_bytes()), previous)
            self.now += 60
            clock.now.return_value = datetime.fromtimestamp(self.now, UTC)
            self.assertEqual(grid.refresh(self.path), self.issue)
            self.assertEqual(calls, [ims.IMS + p for _, p in self.schedule] + [ims.IMS + oldest])
            frames = [grid.live.decode_frame(io.BytesIO(self.dry), p) for _, p in self.schedule]
            expected = grid.build_grid(self.slot, frames)
            expected["published_at"] = self.now
            self.assertEqual(self.path.read_bytes(), json.dumps(expected, separators=(",", ":")).encode())
            self.assertEqual(self.store.rows("radar", 0, self.issue, self.now), [])

    def test_retry_marker_does_not_block_other_current_scans(self):
        oldest, path = self.schedule[0]
        with self.assertRaises(ims.DataUnavailable):
            ims.radar_frame(self.root, oldest, path, Mock(return_value=(self.gray, {})),
                            lambda: self.now, self.now + 50)
        grid.write_snapshot(self.path, {"issue_time": self.issue - 300, "model": grid.MODEL,
                    "station_rate": [[.1, .2, .3, .4]] * 2, "coast_motion": [.1, .2, .3]})
        with (patch.object(grid, "datetime") as clock, patch.object(grid.time, "time", return_value=self.now),
              patch.object(ims, "download", return_value=(self.dry, {})) as get):
            clock.now.return_value = self.slot
            self.assertEqual(grid.refresh(self.path), self.issue - 300)
            self.assertEqual([call.args[0] for call in get.call_args_list],
                             [ims.IMS + p for _, p in self.schedule[1:]])
            self.assertEqual(grid.refresh(self.path), self.issue - 300)
            self.assertEqual(get.call_count, 3)

    def test_attempt_log_distinguishes_rejection_suppression_and_repair(self):
        get = Mock(side_effect=[(self.gray, {}), (self.dry, {})])
        with self.assertLogs(ims.logger, "INFO") as logs:
            with self.assertRaisesRegex(ims.DataUnavailable, "size=940x940 mode=L transparent_zero=True"):
                self.fetch(get)
            self.now = self.issue + 59
            with self.assertRaises(ims.Deferred):
                self.fetch(get)
            self.now += 1
            self.assertEqual(self.fetch(get), self.dry)
            self.assertEqual(self.fetch(get), self.dry)
        attempts = [line for line in logs.output if "radar request" in line]
        self.assertEqual(len(attempts), 2)
        self.assertIn("result=DataUnavailable", attempts[0])
        self.assertIn("result=valid", attempts[1])
        self.assertIn(f"scan={self.stamp}", attempts[1])
        self.assertNotIn(self.url, str(logs.output))
        self.assertEqual(get.call_count, 2)

    def test_partial_fetch_stops_at_provider_and_time_limits(self):
        deadline = self.now + 4
        with (patch.object(grid.time, "time", side_effect=lambda: self.now),
              patch.object(ims, "download", side_effect=[TimeoutError(), ims.ProviderError(429, self.now + 120)]) as get):
            with self.assertRaises(ims.ProviderError):
                grid.direct_frames(self.root, self.slot, deadline, set(), current=True)
            self.assertEqual([call.kwargs["timeout"] for call in get.call_args_list], [4, 4])
            self.now += 60
            with self.assertRaisesRegex(ims.Deferred, "provider cooldown"):
                grid.direct_frames(self.root, self.slot, self.now + 50, set(), current=True)
            self.assertEqual(get.call_count, 2)
            self.now += 60
            with self.assertRaisesRegex(ims.Deferred, "deadline"):
                grid.direct_frames(self.root, self.slot, self.now, set(), current=True)
            self.assertEqual(get.call_count, 2)

    def test_older_candidate_stops_at_first_miss(self):
        with (patch.object(grid.time, "time", return_value=self.now),
              patch.object(ims, "download", side_effect=TimeoutError()) as get):
            with self.assertRaises(ims.DataUnavailable):
                grid.direct_frames(self.root, self.slot, self.now + 50, set(), current=False)
            get.assert_called_once()

    def test_hourly_rollover_cannot_reuse_unrelated_scan(self):
        get = Mock(side_effect=[(self.dry, {}), ims.ProviderError(404), (self.dry, {})])
        self.assertEqual(self.fetch(get), self.dry)
        for hours in (1, 2):
            slot = self.slot + timedelta(hours=hours)
            stamp, path = grid.live.frame_schedule(slot)[-1]
            self.now = int(slot.timestamp())
            if hours == 1:
                with self.assertRaises(ims.DataUnavailable):
                    ims.radar_frame(self.root, int(stamp.timestamp()), path, get, lambda: self.now, self.now + 50)
            else:
                self.assertEqual(ims.radar_frame(self.root, int(stamp.timestamp()), path, get,
                                                 lambda: self.now, self.now + 50), self.dry)
        self.assertEqual(get.call_count, 3)

    def test_reject_bad_data_checksum_even_when_pixels_decode(self):
        damaged = bytearray(self.dry)
        data = damaged.index(b"IDAT")
        size = int.from_bytes(damaged[data - 4:data], "big")
        damaged[data + 4 + size] ^= 1
        grid.live.decode_frame(io.BytesIO(damaged), self.url)
        with self.assertRaises(ims.DataUnavailable):
            ims.verified_radar(bytes(damaged), self.stamp)

    def test_rate_limit_without_retry_after_also_defers_station_requests(self):
        get = Mock(side_effect=ims.ProviderError(429))
        with self.assertRaises(ims.ProviderError):
            self.fetch(get)
        with self.assertRaisesRegex(ims.Deferred, "provider cooldown"):
            ims.ims_request(self.root, ims.IMS, get, lambda: self.now + 59, self.now + 80, 20)
        get.assert_called_once()

    def test_only_current_quartet_continues_after_a_failed_lookup(self):
        def lookup(root, stamp, path, deadline):
            if stamp in (self.stamp, self.issue - 1800):
                raise ims.DataUnavailable("missing")
            return self.dry

        with (patch.object(grid, "datetime") as clock, self.assertLogs(level="WARNING"),
              patch.object(ims, "direct_radar", side_effect=lookup) as fetch):
            clock.now.return_value = self.slot
            with self.assertRaises(grid.live.RadarUnavailable):
                grid.refresh(self.path)
        expected = [t for t, _ in self.schedule] + [self.issue - 1800]
        self.assertEqual([call.args[1] for call in fetch.call_args_list], expected)
        self.assertFalse(self.path.exists())

    def test_slow_quartet_cannot_retry_an_expired_marker_in_the_same_refresh(self):
        self.now = self.issue + 30
        calls = []

        def get(url, timeout):
            calls.append(url)
            if url.endswith(self.schedule[0][1]):
                raise ims.ProviderError(404)
            if url in [ims.IMS + name for _, name in self.schedule]:
                self.now += 11
            return self.dry, {}

        with (patch.object(grid, "datetime") as clock, self.assertLogs(level="WARNING"),
              patch.object(ims, "download", get), patch.object(grid.time, "time", side_effect=lambda: self.now)):
            clock.now.return_value = datetime.fromtimestamp(self.now, UTC)
            with self.assertRaises(grid.live.RadarUnavailable):
                grid.refresh(self.path)
            self.assertEqual(self.now, self.issue + 63)
            self.assertEqual(calls, [ims.IMS + name for _, name in self.schedule])
            self.now = self.issue + 90
            clock.now.return_value = datetime.fromtimestamp(self.now, UTC)
            with patch.object(ims, "download", return_value=(self.dry, {})) as corrected:
                self.assertEqual(grid.refresh(self.path), self.issue)
                corrected.assert_called_once()
