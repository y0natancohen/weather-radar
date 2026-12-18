from __future__ import annotations

import io
import json
import tempfile
import time
import unittest
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import Mock, patch
from urllib.error import HTTPError

import collect_sources as c
from optional_sources import GFS_UNITS, VARIABLES
from PIL import Image
from source_store import Record, SourceStore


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

    @patch("collect_sources.shutil.disk_usage")
    def test_empty_metar_does_not_advance_success_and_can_recover(self, usage):
        usage.return_value.free = 8 * 1024**3
        now = int(time.time())
        last_success = now - 600
        self.store.set_poll("metar", now, 0, last_success, None)
        for expected, payload in enumerate((b"", b"[]"), 1):
            with (
                self.subTest(payload=payload),
                self.assertLogs("collect_sources", level="ERROR"),
            ):
                errors = c.run_tick(
                    self.root,
                    ["metar"],
                    get=Mock(return_value=(payload, {})),
                    clock=Mock(return_value=now),
                )
                self.assertEqual(errors, 1)
                state = self.store.poll("metar")
                self.assertEqual(state["failures"], expected)
                self.assertIsNotNone(state["error"])
                self.assertEqual(state["last_success"], last_success)
                self.assertGreater(state["next_due"], now)
                now = state["next_due"]
        self.assertEqual(self.store.rows("metar", 0, now, now), [])

        observation = datetime.fromtimestamp(now - 120, UTC)
        report = {
            "icaoId": "LLBG",
            "obsTime": now - 120,
            "receiptTime": datetime.fromtimestamp(now - 60, UTC).isoformat(),
            "rawOb": f"METAR LLBG {observation:%d%H%M}Z 20004KT CAVOK 20/09 Q1018",
        }
        errors = c.run_tick(
            self.root,
            ["metar"],
            get=Mock(return_value=(json.dumps([report]).encode(), {})),
            clock=lambda: now,
        )
        self.assertEqual(errors, 0)
        state = self.store.poll("metar")
        self.assertEqual(
            (state["last_success"], state["failures"], state["error"]), (now, 0, None)
        )
        report = self.store.rows("metar", 0, now, now)[0].value
        self.assertIsNone(report["rain"])
        self.assertTrue(report["observed_cavok"])

    @patch("collect_sources.shutil.disk_usage")
    def test_malformed_metar_does_not_block_sounding(self, usage):
        usage.return_value.free = 8 * 1024**3
        now = 18000
        sounding = (
            b"time,longitude,latitude,pressure_hPa\n"
            b"1970-01-01 00:00:00,34.81,32.0,850\n"
        )

        def get(url, timeout):
            return (b"[null]" if "/metar" in url else sounding), {}

        with self.assertLogs("collect_sources", level="ERROR"):
            errors = c.run_tick(
                self.root, ["metar", "sounding"], get=get, clock=lambda: now
            )
        self.assertEqual(errors, 1)
        self.assertIsNone(self.store.poll("metar")["last_success"])
        self.assertGreater(self.store.poll("metar")["next_due"], now)
        self.assertEqual(self.store.poll("sounding")["last_success"], now)
        self.assertEqual(len(self.store.rows("sounding", 0, now, 2**40)), 1)

    @patch("collect_sources.shutil.disk_usage")
    def test_partial_gfs_retains_prior_observation_and_marks_poll_failed(self, usage):
        usage.return_value.free = 8 * 1024**3
        now = 3600
        self.store.set_poll("gfs", now, 0, 0, None)
        prior = {
            "model": "gfs_seamless",
            "previous_day": 1,
            "fields": {"precipitation": 1.2},
        }
        self.store.put("gfs", [Record("onshore", now, prior)], received=now - 1)

        def location(lon, values):
            return {
                "latitude": 32.08,
                "longitude": lon,
                "utc_offset_seconds": 0,
                "hourly_units": {
                    "time": "iso8601",
                    **{k + "_previous_day1": v for k, v in GFS_UNITS.items()},
                },
                "hourly": {
                    "time": ["1970-01-01T01:00", "1970-01-01T02:00"],
                    **{k + "_previous_day1": values for k in VARIABLES},
                },
            }

        response = [location(34.78, [None, 0]), location(34.40, [2, 3])]
        with self.assertLogs("collect_sources", level="ERROR"):
            errors = c.run_tick(
                self.root,
                ["gfs"],
                get=Mock(return_value=(json.dumps(response).encode(), {})),
                clock=lambda: now,
            )
        self.assertEqual(errors, 1)
        poll = self.store.poll("gfs")
        self.assertEqual((poll["failures"], poll["last_success"]), (1, 0))
        self.assertIn("GFS omitted 1 empty", poll["error"])
        self.assertIn("saved 3 revisions", poll["error"])
        self.assertGreater(poll["next_due"], now)
        rows = {
            (r.key, r.observed): r.value for r in self.store.rows("gfs", 0, 7200, 2**40)
        }
        self.assertEqual(rows["onshore", now], prior)
        self.assertEqual(rows["onshore", 7200]["fields"]["precipitation"], 0)
        self.assertEqual(rows["offshore", now]["fields"]["precipitation"], 2)
        self.assertEqual(rows["offshore", 7200]["fields"]["precipitation"], 3)

    def test_malformed_retry_after_keeps_provider_cooldown(self):
        now = int(time.time())

        def limited(url, timeout):
            raise HTTPError(url, 429, "busy", {"Retry-After": "not-a-date"}, None)

        with self.assertLogs("collect_sources", level="ERROR"):
            errors = c.run_tick(self.root, ["kfar"], get=limited, clock=lambda: now)
        self.assertEqual(errors, 1)
        cooldown = self.store.poll("provider:ims.gov.il")
        self.assertIn("429", cooldown["error"])
        self.assertIn("invalid Retry-After", cooldown["error"])
        self.assertGreater(cooldown["next_due"], now)
        self.assertEqual(
            c.run_tick(
                self.root,
                ["stations"],
                get=lambda *args, **kwargs: self.fail("Provider polled too soon"),
                clock=lambda: cooldown["next_due"] - 1,
            ),
            0,
        )

    def test_due_source_past_deadline_records_a_failed_poll(self):
        now = int(time.time())
        for name, times in [
            ("kfar", [now, now + 50]),
            ("stations", [now, now, now + 55, now + 55]),
        ]:
            with (
                self.subTest(name=name),
                self.assertLogs("collect_sources", level="ERROR"),
            ):
                errors = c.run_tick(
                    self.root,
                    [name],
                    get=lambda *args, **kwargs: self.fail("Exceeded budget"),
                    clock=Mock(side_effect=times),
                )
                self.assertEqual(errors, 1)
                state = self.store.poll(name)
                self.assertIn("deadline", state["error"])
                self.assertIsNone(state["last_success"])
                self.assertEqual(state["failures"], 1)
                self.assertGreater(state["next_due"], times[-1])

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
        def get(url, timeout=15):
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
