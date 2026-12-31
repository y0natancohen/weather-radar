from __future__ import annotations

import io
import json
import sys
import tempfile
import threading
import unittest
from contextlib import closing
from datetime import UTC, datetime
from http.server import HTTPServer
from pathlib import Path
from unittest.mock import Mock, patch

import live_client
import numpy as np
from live_client import WINTER, Network, observation_panel, packets
from PIL import Image

from serving.source_store import Record, SourceStore

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "serving"))
import champion
import mobile
from predictor import CHAMPION, wet30, wet60
from serving.public import publish


class LiveClientTest(unittest.TestCase):
    def test_donor_visibility_and_time_cutoff(self):
        first = 29940000
        issue = first + 260

        def reading(t, station, **values):
            return dict(
                sid=station,
                date_for_sort=datetime.fromtimestamp(t * 60, WINTER).strftime(
                    "%Y%m%d%H%M"
                ),
                **values,
            )

        rows = [reading(t, "275", Rain=0.5) for t in range(first, issue - 29, 5)]
        rows.extend(
            [
                reading(issue - 30, "178", RH=90),
                reading(issue - 30, "54", RH=50),
                reading(issue - 25, "275", Rain=100),
            ]
        )
        data = observation_panel(issue, first, rows, {})
        packet = next(packets(Network(data, first), np.array([52]), 15))
        self.assertEqual(packet["features"]["surface_rh"], 70)
        self.assertEqual(packet["subsets"]["without_coast_surface"]["surface_rh"], 50)
        self.assertAlmostEqual(
            packet["subsets"]["kfar_peers"]["peer_mean30"], np.log1p(6), places=6
        )
        self.assertAlmostEqual(
            packet["subsets"]["kfar_peers"]["peer_nearestrate"], np.log1p(6), places=6
        )
        late = observation_panel(issue + 5, first, rows[:-1], {})
        packet = next(packets(Network(late, first), np.array([53]), 15))
        self.assertEqual(packet["subsets"]["kfar_peers"], {})

    def test_coast_retries_only_the_invalid_scan(self):
        issue = int(datetime(2024, 2, 5, 16, 50, tzinfo=UTC).timestamp()) // 60
        now = issue * 60 + 5
        last = live_client.scan_stamp(issue - 10)
        calls = []

        def get(url, timeout):
            stamp = url.split("_")[-2]
            calls.append(stamp)
            if stamp == last and now < issue * 60 + 60:
                return b"corrupt", {}
            return (ROOT / "research/32-maximum/backfill-cache" / (stamp + ".png")).read_bytes(), {}

        with (tempfile.TemporaryDirectory() as tmp, patch.object(live_client.ims, "download", get),
              patch.object(live_client.time, "time", side_effect=lambda: now)):
            root = Path(tmp)
            with self.assertRaises(live_client.ims.DataUnavailable):
                live_client.radar_inputs(issue, root, root / "sources")
            self.assertEqual(len(calls), 4)
            now += 60
            projected, scans = live_client.radar_inputs(issue, root, root / "sources")
            self.assertEqual(projected.shape, (3, 3))
            self.assertEqual(set(scans), {issue - 20, issue - 10})
            self.assertEqual(len(calls), 5)
            self.assertEqual(calls[-1], last)
            self.assertFalse((root / "sources/sources.sqlite3").exists())

    def test_coast_respects_provider_cooldown_before_fanout_and_between_attempts(self):
        issue = 29940000
        now = issue * 60
        with (tempfile.TemporaryDirectory() as tmp, patch.object(live_client.ims, "download") as get,
              patch.object(live_client.time, "time", return_value=now)):
            root = Path(tmp)
            def throttle():
                SourceStore(root / "radar-fetch").extend_cooldown("provider:ims.gov.il", now + 90, "429")
            get.side_effect = ConnectionError()
            with patch.object(live_client.time, "sleep", side_effect=lambda _: throttle()):
                with self.assertRaises(live_client.ims.Deferred):
                    live_client.station_download(root, "unused", now + 40)
            get.assert_called_once()
            get.reset_mock()
            with self.assertRaises(live_client.ims.Deferred):
                live_client.fetch_inputs(issue, issue - 260, root, root)
            root = root / "other"
            store = SourceStore(root)
            store.extend_cooldown("provider:ims.gov.il", now + 120, "429")
            with self.assertRaises(live_client.ims.Deferred):
                live_client.fetch_inputs(issue, issue - 260, root, root)
            get.assert_not_called()

    def test_simultaneous_station_errors_reach_publisher(self):
        download = Mock(side_effect=[TimeoutError(), ConnectionError()])
        with self.assertRaises(ExceptionGroup) as caught:
            live_client.station_rows(29940000, 29940260, download)
        self.assertCountEqual([type(e) for e in caught.exception.exceptions],
                              [TimeoutError, ConnectionError])

    def test_invalid_station_rows_cannot_become_measurements(self):
        first = 29940000
        stamp = datetime.fromtimestamp(first * 60, WINTER).strftime("%Y%m%d%H%M")
        row = {"sid": "275", "date_for_sort": stamp, "Rain": 0}
        for rows in ([{**row, "Rain": True}], [row, {**row, "Rain": 1}]):
            with self.subTest(rows=rows), self.assertRaises((TypeError, ValueError)):
                observation_panel(first + 260, first, rows, {})

    def test_cache_without_station_data_preserves_previous_snapshot(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "coast.json"
            prior = {"issue_time": 1, "subset_fields": {}}
            path.write_text(json.dumps(prior))
            with self.assertRaisesRegex(ValueError, "observations unavailable"):
                live_client.refresh(path, "http://127.0.0.1:1", root / "empty-cache")
            self.assertEqual(json.loads(path.read_bytes()), prior)

    def test_missing_radar_and_missing_fit_are_distinct_failed_issues(self):
        issue = int(datetime(2024, 2, 5, 16, 50, tzinfo=UTC).timestamp())
        with tempfile.TemporaryDirectory() as folder, patch.object(live_client, "time") as clock:
            clock.time.return_value = issue + 5
            root = Path(folder)
            store = SourceStore(root)
            store.put("station", [Record("275", issue - 1800, {})], received=issue)
            store.put("coast_minute", [Record("299", issue - 1200, 0)], received=issue)
            path = root / "coast.json"
            prior = {"issue_time": issue - 300}
            path.write_text(json.dumps(prior))
            with closing(store.connect()) as db:
                def check_skip(reason):
                    self.assertEqual(json.loads(path.read_bytes()), prior)
                    self.assertIsNone(store.get_issue("coast", issue))
                    self.assertEqual(db.execute(
                        "SELECT reason FROM skipped WHERE product=? AND issued=?", ("coast", issue)
                    ).fetchone(), (reason,))

                with self.assertRaisesRegex(FileNotFoundError, "radar"):
                    live_client.refresh(path, "unused", root)
                check_skip("missing_radar")
                base = dict(model=live_client.MODEL, issue_time=issue, leads=[
                    dict(lead_minutes=h, wet_probability=.2, active=True) for h in (15, 30, 60)
                ])
                with patch.object(live_client, "issue_forecast", return_value=base), patch(
                    "challenger.load_fit", side_effect=FileNotFoundError("fit.json")
                ), self.assertRaisesRegex(FileNotFoundError, "fit.json"):
                    live_client.refresh(path, "unused", source_cache=root, auxiliary_cache=root)
                check_skip("phase51_FileNotFoundError")

    def assert_reader_contract(self, snapshot, *, calibrated):
        issue = snapshot["issue_time"]
        grid = dict(version=1, issue_time=issue, scan_time=issue-600, published_at=issue+5,
                    model="regional_transitions_v3", station_radar_30=.2, grid=dict(mobile.OVERLAY, x0=461, y0=463, width=1, height=1),
                    station_rate=[[.1,.2,.3,.4]] * 2, coast_motion=[.1,.4,.8],
                    motion={str(h): [[.5]] for h in (5,10,20,25,35,40,45,50,55)},
                    leads=[dict(minutes=h, target_time=issue+60*h, experimental=h!=15,
                                wet_probability=[[.2]], wet_shares=[.1,.2,.3,.4])
                           for h in (0,15,30,60)])
        coast = dict(snapshot, published_at=issue+5)
        if not calibrated:
            with self.assertRaisesRegex(ValueError, "Unexpected Coast model"):
                CHAMPION.predict(grid, coast, issue+10)
            return
        combined = CHAMPION.predict(grid, coast, issue+10)
        public = publish.project(combined)
        private = mobile.forecast_v2(combined, (32.058, 34.7588), "current", issue+15)
        self.assertNotIn("input_health", json.dumps([public, private]))
        self.assertEqual(public["model"], private["model"])
        for raw, row, projected in zip(snapshot["leads"], private["coast"]["forecasts"],
                                       public["leads"][1:], strict=True):
            p = raw["wet_probability"]
            if raw["lead_minutes"] == 30:
                p = wet30(p, .2)
            elif raw["lead_minutes"] == 60:
                p = wet60(p, .2)
            p = .75 * p + .25 * {15: .1, 30: .4, 60: .8}[raw["lead_minutes"]]
            self.assertEqual(projected["wet_probability"], [[p]])
            self.assertEqual(row["wet_probability"], p)
            threshold = mobile.POLICY["coast"]["thresholds"][str(raw["lead_minutes"])]
            self.assertEqual(row["rain_threshold"], threshold)
            self.assertEqual(row["rain_signal"], p >= threshold)

    def test_archived_wet_quartet_and_station_packets_match_cache(self):
        self.assert_forecast_parity(wet=True)

    def test_dry_quartet_and_station_packets_match_cache(self):
        self.assert_forecast_parity(wet=False)

    def assert_forecast_parity(self, wet):
        issue = int(datetime(2024, 2, 5, 16, 50, tzinfo=UTC).timestamp()) // 60
        first = issue - issue % 10 - 260
        gauge = {t: 0.1 if wet and t % 7 == 0 else 0.0 for t in range(first - 4, issue - 19)}
        rows = [
            dict(sid=sid, date_for_sort=datetime.fromtimestamp(t * 60, WINTER).strftime("%Y%m%d%H%M"),
                 Rain=0.5 if wet else 0.0, RH=70.0)
            for t in range(first, issue - 29, 10)
            for sid in live_client.IDS
        ]
        images = {
            stamp: (ROOT / "research/32-maximum/backfill-cache" / (stamp + ".png")).read_bytes()
            for stamp in (live_client.scan_stamp(issue - age) for age in live_client.OFFSETS)
        }

        if not wet:
            with Image.open(io.BytesIO(next(iter(images.values())))) as source:
                source.paste(0, (0, 0, *source.size))
                encoded = io.BytesIO()
                source.save(encoded, format="PNG", transparency=0)
            images = dict.fromkeys(images, encoded.getvalue())

        def ims_packet(url):
            if url.endswith(".png"):
                return images[url.split("_")[-2]]
            if "/Rain_1_min/" in url:
                records = [dict(sid="299", orig_winter_date=datetime.fromtimestamp(t * 60, WINTER).isoformat(),
                                Rain_1_min=v) for t, v in gauge.items()]
            else:
                sites = url.split("all_data_time_range/")[1].split("/")[0].split("&")
                records = [row for row in rows if row["sid"] in sites]
            return json.dumps({"data": {"records": records}}).encode()

        with tempfile.TemporaryDirectory() as folder, HTTPServer(("127.0.0.1", 0), champion.Handler) as server:
            store = SourceStore(Path(folder) / "cache")
            issue_at = issue * 60
            store.put("station", [Record(r["sid"], live_client.minute(r["date_for_sort"]) * 60, r)
                                  for r in rows], received=issue_at)
            store.put("coast_minute", [Record("299", t * 60, v) for t, v in gauge.items()], received=issue_at)
            store.put("coast_minute", [Record("299", (issue - 20) * 60, 99)], received=issue_at + 1)
            for age in live_client.OFFSETS:
                minute = issue - age
                store.tile("radar", "ims", minute * 60, images[live_client.scan_stamp(minute)],
                           received=issue_at)
            server.coast_model = champion.coast_binary.load_model()
            server.coast_blend = champion.coast_blend.load_model()
            thread = threading.Thread(target=server.serve_forever)
            thread.start()
            try:
                endpoint = f"http://127.0.0.1:{server.server_port}/predict/coast"
                # IMS has no test endpoint. Both paths receive the same archived radar and station fixture.
                with (
                    patch.object(live_client.ims, "download", side_effect=lambda url, timeout: (ims_packet(url), {})),
                    patch.object(live_client.ims.time, "time", return_value=issue_at + 5),
                ):
                    direct = live_client.issue_forecast(issue, endpoint, Path(folder))
                    with patch.object(live_client, "time") as clock:
                        clock.time.return_value = issue_at + 5
                        production = Path(folder) / "production.json"
                        live_client.refresh(production, endpoint, auxiliary_cache=store.root)
                        snapshot = json.loads(production.read_bytes())
                        self.assertEqual(snapshot["model"], "coast_motion_25_v1")
                        phase51 = live_client.production_forecast(direct, store.root)
                        self.assertEqual(phase51["model"], "coast_phase51_full_strength")
                        self.assert_reader_contract(phase51, calibrated=False)
                        initial = [r["wet_probability"] for r in phase51["leads"]]
                        self.assertEqual(snapshot["motion"]["phase51_probabilities"], initial)
                        self.assertNotEqual(snapshot["leads"][0]["wet_probability"], initial[0])
                        self.assertEqual([r["observed"] for r in snapshot["motion"]["radar"]],
                                         [issue_at - age*60 for age in live_client.OFFSETS])
                        self.assert_reader_contract(snapshot, calibrated=True)
                        fallback = live_client.production_forecast(direct, Path(folder) / "absent")
                        self.assertEqual(fallback["model"], live_client.MODEL)
                        self.assertIn("auxiliary_cache_missing", fallback["input_health"]["gaps"])
                        self.assert_reader_contract(fallback, calibrated=False)
                        health = snapshot["input_health"]
                        self.assertEqual(health["kfar_age_seconds"], 1800)
                        self.assertEqual(health["coast_missing_minutes"], 0)
                        self.assertIn("gfs.onshore_cloud_cover_low", health["missing_by_lead"]["15"])
                        self.assertIn("gfs.offshore_cloud_cover_low", health["zero_weight"])
                        self.assertNotIn("metar.rain_code", health["zero_weight"])
                        self.assertNotIn("kfar_late", health["gaps"])
                        for row, base in zip(phase51["leads"], direct["leads"], strict=True):
                            lead = str(row["lead_minutes"])
                            self.assertEqual(snapshot["phase51"]["packet"]["champion"]["probability"][lead],
                                             base["wet_probability"])
                            self.assertEqual(row["active"], wet)
                            self.assertEqual(row["wet_probability"] == base["wet_probability"], not wet)
                        live_client.refresh(production, "http://127.0.0.1:1", auxiliary_cache=store.root)
                        self.assertEqual(json.loads(production.read_bytes()), snapshot)
                        rows[:] = [r for r in rows if r["sid"] != "275" or
                                   live_client.minute(r["date_for_sort"]) <= issue - 50]
                        del gauge[issue - 20]
                        delayed = Path(folder) / "delayed.json"
                        with self.assertLogs("live_client", level="WARNING"):
                            live_client.refresh(delayed, endpoint, auxiliary_cache=store.root)
                        degraded = json.loads(delayed.read_bytes())
                        quality = degraded["input_health"]
                        self.assertEqual(quality["kfar_age_seconds"], 3000)
                        self.assertEqual(quality["coast_missing_minutes"], 1)
                        self.assertIn("coast_hour_incomplete", quality["gaps"])
                        self.assertIn("kfar_late", quality["gaps"])
                        self.assertEqual(degraded["leads"][0]["request"]["subsets"]["kfar_peers"], {})
                        rows[:] = [r for r in rows if r["sid"] != "275"]
                        gauge.clear()
                        missing = Path(folder) / "missing.json"
                        with self.assertLogs("live_client", level="WARNING"):
                            live_client.refresh(missing, endpoint, auxiliary_cache=store.root)
                        quality = json.loads(missing.read_bytes())["input_health"]
                        self.assertEqual(quality["coast_missing_minutes"], 60)
                        self.assertIsNone(quality["kfar_age_seconds"])
                        self.assertIn("kfar_missing", quality["gaps"])
                with patch.object(live_client, "time") as clock:
                    clock.time.return_value = issue_at + 5
                    path = Path(folder) / "coast.json"
                    live_client.refresh(path, endpoint, store.root)
                    cached = json.loads(path.read_bytes())
                    path.unlink()
                    live_client.refresh(path, "http://127.0.0.1:1", store.root)
                    self.assertEqual(json.loads(path.read_bytes()), cached)
            finally:
                server.shutdown()
                thread.join()
            self.assertEqual(cached["published_at"], issue_at + 5)
            self.assertEqual(cached["inputs"]["as_of"], issue_at)
            self.assertEqual(len(cached["inputs"]["radar"]), 4)
            self.assertTrue(all(cached["subset_fields"].values()))
            self.assertEqual({k: cached[k] for k in direct}, direct)
            self.assertEqual([lead["active"] for lead in direct["leads"]], [wet] * 3)
