import io
import json
import tempfile
import time
import unittest
from datetime import UTC, datetime
from pathlib import Path

from PIL import Image

import collect_sources as c
from source_store import SourceStore


def body(rows):
    return json.dumps({"data": {"records": rows}}).encode()


def at(stamp):
    return int(datetime.fromisoformat(stamp).replace(tzinfo=c.live_gauge.WINTER).timestamp())


class CollectorTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.store = SourceStore(self.root)

    def test_low_space_defers_municipal_acquisition(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        with patch("collect_sources.shutil.disk_usage", return_value=SimpleNamespace(free=1000)):
            errors = c.run_tick(self.root, ["municipal"], get=lambda *a, **kw: self.fail("Unexpected fetch"))
        self.assertEqual(errors, 1)
        self.assertEqual(self.store.poll("municipal")["error"], "Low disk space")

    def test_municipal_missing_aliases_revisions_and_receipts(self):
        stamp = "2026-12-10 10:10:00"
        now = at(stamp)
        def packet(amount):
            return json.dumps({"data": {"hourly_observations_map": {stamp: {
                "224": {"Rain": 0}, "557": {"Rain": amount}, "558": {},
                "559": {"Rain": None}, "82": {"Rain": 1}, "83": {"Rain": 3},
            }}}}).encode()
        a = c.municipal_records(packet(1), now)
        self.assertEqual({record.key for record in a}, {"224", "557"})
        self.store.put("municipal", a, received=now + 300)
        self.store.put("municipal", c.municipal_records(packet(1.5), now), received=now + 600)
        values = lambda t: {r.key: r.value for r in self.store.rows("municipal", now, now, t)}
        self.assertEqual(values(now), {})
        self.assertEqual(values(now + 599), {"224": 0, "557": 1})
        self.assertEqual(values(now + 600), {"224": 0, "557": 1.5})
        with self.assertRaises(ValueError):
            c.municipal_records(packet(-1), now)

    def test_station_identity_missing_fields_and_window(self):
        now = at("2026-12-10 10:00")
        rows = [{"sid": "275", "date_for_sort": key, "Rain": rain, "WS": "-", "RH": 75}
                for key, rain in (("202612100950", "0"), ("202612101000", None), ("202612101005", 1))]
        records = c.station_records(body(rows), "kfar", now - 600, now)
        self.assertEqual([r.observed for r in records], [now - 600, now])
        self.assertEqual(records[0].value["Rain"], 0)
        self.assertNotIn("Rain", records[1].value)
        self.assertNotIn("WS", records[0].value)
        with self.assertRaises(ValueError):
            c.station_records(body(rows + [dict(rows[0], sid="83")]), "kfar", now - 600, now)
        with self.assertRaises(ValueError):
            c.station_records(body(rows + [dict(rows[0], Rain=1)]), "kfar", now - 600, now)

    def test_quota_persisted_shared_host_and_recovery_after_restart(self):
        now = int(time.time())
        calls = []
        def limited(url, timeout=15):
            calls.append(url)
            raise c.ProviderError(429, now + 600)
        self.assertEqual(c.run_tick(self.root, ["coast_minute", "municipal"], get=limited, clock=lambda: now), 1)
        self.assertEqual(len(calls), 1)
        self.assertEqual(self.store.poll("provider:ims.gov.il")["next_due"], now + 600)
        self.assertEqual(c.run_tick(self.root, ["municipal"], get=limited, clock=lambda: now + 599), 0)
        self.assertEqual(len(calls), 1)
        stamp = "2026-12-10 10:10:00"
        packet = json.dumps({"data": {"hourly_observations_map": {stamp: {"224": {"Rain": 0}}}}}).encode()
        self.assertEqual(c.run_tick(self.root, ["municipal"], get=lambda url, timeout=15: (packet, {}),
                                    clock=lambda: max(now + 601, at(stamp) + 601)), 0)
        self.assertEqual(self.store.poll("municipal")["failures"], 0)

    def test_schema_failure_does_not_record_success(self):
        now = int(time.time())
        self.assertEqual(c.run_tick(self.root, ["kfar"], get=lambda url, timeout=15: (b"{}", {}), clock=lambda: now), 1)
        state = self.store.poll("kfar")
        self.assertIsNone(state["last_success"])
        self.assertGreaterEqual(state["next_due"], now + 900)

    def test_radar_recognizes_frames_and_reuses_cached_bytes(self):
        # The fixed clock is later than real validation time so successive reads see persisted receipts.
        now = int(time.time()) // 300 * 300 + 600
        frames = []
        for stamp in range(now - 1500, now, 300):
            local = datetime.fromtimestamp(stamp, c.ISRAEL)
            frames.append({"forecast_time": local.strftime("%Y-%m-%d %H:%M:%S"),
                           "file_name": c.RADAR_PREFIX + local.strftime("%Y%m%d%H%M") + "_0.png",
                           "type": "IMSRadar4GIS"})
        image = Image.new("P", (940, 940))
        image.putpalette([0, 0, 0, 1, 101, 239])
        stream = io.BytesIO()
        image.save(stream, format="PNG", transparency=0)
        calls = []
        def get(url):
            calls.append(url)
            if url.endswith("radar_satellite"):
                return json.dumps({"data": {"types": {"IMSRadar": frames}}}).encode(), {}
            return stream.getvalue(), {}
        self.assertEqual(c.collect_radar(self.store, now, get), 5)
        self.assertEqual(c.collect_radar(self.store, now, get), 0)
        self.assertEqual(len(calls), 6)
        digest = self.store.rows("radar", now - 1500, now, now)[0].value
        path = self.store.tile_path(digest)
        path.write_bytes(b"damaged")
        self.assertEqual(c.collect_radar(self.store, now, get), 5)
        self.assertEqual(path.read_bytes(), stream.getvalue())
        path.unlink()
        self.assertEqual(c.collect_radar(self.store, now, get), 5)
        self.assertEqual(path.read_bytes(), stream.getvalue())

    def test_retry_after_http_date(self):
        self.assertEqual(c.retry_time("30", 1000), 1030)
        stamp = datetime(2026, 12, 10, 15, 20, tzinfo=UTC)
        self.assertEqual(c.retry_time("Thu, 10 Dec 2026 15:20:00 GMT", 1000), stamp.timestamp())


if __name__ == "__main__":
    unittest.main()
