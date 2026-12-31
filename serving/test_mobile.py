from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
import json
from pathlib import Path
import socket
from tempfile import TemporaryDirectory
from threading import Thread
import time
import unittest
from unittest.mock import patch

import mobile


COAST = (32.058, 34.7588)
NEIGHBOR = (32.058, 34.755)
MODEL = "coast84_motion25"


def snapshot(issue):
    return dict(version=1, issue_time=issue, scan_time=issue-600,
                intermediate={str(h): [[.2,.3],[.4,.5]] for h in (5,10,20,25,35,40,45,50,55)},
                model=MODEL, published_at=issue, coast_cell=None,
                grid=dict(width=2, height=2, x0=460, y0=462, **mobile.OVERLAY),
                leads=[dict(minutes=h, target_time=issue+60*h, experimental=h!=15,
                            wet_shares=[.1,.2,.3,.4], wet_probability=[[.1,.2],[.3,p]])
                       for h,p in [(0,.3),(15,.1),(30,.2),(60,.4)]])


class MobileForecastTest(unittest.TestCase):
    def setUp(self):
        self.issue = int(time.time()/300)*300
        self.grid = snapshot(self.issue)

    def test_both_policies_include_threshold_equality(self):
        for product, leads in (("grid", range(0, 61, 5)), ("coast", range(5, 61, 5))):
            for lead in leads:
                threshold = mobile.POLICY[product]["thresholds"][str(lead)]
                self.assertTrue(mobile.decision(product, lead, threshold)["rain_signal"])
                self.assertFalse(mobile.decision(product, lead, threshold - 1e-8)["rain_signal"])
        rows = mobile.forecast(self.grid, COAST, "home", self.issue)["forecasts"]
        self.assertTrue(rows[0]["rain_signal"])
        self.assertEqual(rows[0]["probabilities"][0], .7)

    def test_timeline_uses_final_cell_mass_and_lead_specific_thresholds(self):
        self.grid["coast_cell"] = [1, 1]
        self.grid["leads"][0]["wet_shares"] = [1, 0, 0, 0]
        self.grid["leads"][1]["wet_shares"] = [0, 1, 0, 0]
        for point, product, x in ((COAST, "coast", 1), (NEIGHBOR, "grid", 0)):
            wet = mobile.POLICY[product]["thresholds"]["5"]
            self.grid["intermediate"]["5"][1][x] = wet
            result = mobile.forecast_v2(self.grid, point, "current", self.issue)
            rows = result["grid"]["intermediate"]
            self.assertEqual([r["lead_minutes"] for r in rows], [5,10,20,25,35,40,45,50,55])
            self.assertEqual(rows[0]["target_at"], mobile.utc(self.issue + 300))
            self.assertEqual(rows[0]["rain_threshold"], wet)
            self.assertTrue(rows[0]["rain_signal"])
            self.assertAlmostEqual(rows[0]["probabilities"][1], wet * (6/7 if x else 2/3))
            self.assertAlmostEqual(sum(rows[0]["probabilities"]), 1)
        for row in self.grid["leads"][:2]:
            row["wet_probability"][1][1] = 0
        self.grid["intermediate"]["5"][1][1] = .6
        first = mobile.forecast_v2(self.grid, COAST, "home", self.issue)["grid"]["intermediate"][0]
        self.assertAlmostEqual(first["probabilities"][1], .4)
        self.assertAlmostEqual(first["probabilities"][2], .2)

    def test_cell_specific_intensity(self):
        for row in self.grid["leads"]:
            row["wet_shares"] = [[[1,0,0,0], [0,1,0,0]], [[0,0,1,0], [0,0,0,1]]]
        result = mobile.forecast(self.grid, COAST, "home", self.issue)
        for row, wet in zip(result["forecasts"], (.3, .1, .2, .4)):
            self.assertEqual(row["probabilities"], [1-wet, 0, 0, 0, wet])

    def test_fused_cell_switches_only_future_decisions_and_expires_at_15_minutes(self):
        self.grid["coast_cell"] = [1, 1]
        here = mobile.forecast(self.grid, COAST, "home", self.issue)["forecasts"]
        nearby = mobile.forecast(self.grid, NEIGHBOR, "current", self.issue)["forecasts"]
        self.assertEqual([r["rain_signal"] for r in here], [True, False, False, True])
        self.assertEqual([r["rain_signal"] for r in nearby],
                         [.3 >= mobile.POLICY["grid"]["thresholds"][str(h)] for h in (0, 15, 30, 60)])
        for row, other in zip(here, nearby):
            lead = str(row["lead_minutes"])
            policy = "grid" if lead == "0" else "coast"
            self.assertEqual(row["rain_threshold"], mobile.POLICY[policy]["thresholds"][lead])
            self.assertEqual(other["rain_threshold"], mobile.POLICY["grid"]["thresholds"][lead])
        with self.assertRaises(mobile.APIError) as error:
            mobile.forecast(self.grid, COAST, "home", self.issue + 900)
        self.assertEqual(error.exception.status, 503)

    def test_point_projection_and_probability_order(self):
        result = mobile.forecast(self.grid, COAST, "home", self.issue+60)
        self.assertEqual(result["classes"], ["dry","light","moderate","heavy","violent"])
        self.assertEqual(result["status"], "fresh")
        self.assertEqual([r["lead_minutes"] for r in result["forecasts"]], [0,15,30,60])
        for row,wet in zip(result["forecasts"],(.3,.1,.2,.4)):
            self.assertAlmostEqual(sum(row["probabilities"]),1)
            self.assertAlmostEqual(row["probabilities"][0],1-wet)
            self.assertAlmostEqual(row["probabilities"][-1],wet*.4)
            self.assertEqual(row["experimental"],row["lead_minutes"]!=15)
            self.assertEqual(row["target_at"],mobile.utc(self.issue+row["lead_minutes"]*60))

    def test_stale_and_expiry_preserve_scan_clock(self):
        result=mobile.forecast(self.grid,COAST,"current",self.issue+400)
        self.assertEqual(result["status"],"stale")
        self.assertEqual(result["issued_at"],mobile.utc(self.issue))
        with self.assertRaises(mobile.APIError) as error:
            mobile.forecast(self.grid,COAST,"current",self.issue+1800)
        self.assertEqual(error.exception.status,503)

    def test_outside_crop_and_invalid_coordinates(self):
        with self.assertRaises(mobile.APIError) as error:
            mobile.forecast(self.grid,(0,4),"current",self.issue)
        self.assertEqual(error.exception.code,"outside_coverage")
        for value in [True, "5", float("nan"), 100]:
            with self.assertRaises(mobile.APIError):
                mobile.coordinates(dict(latitude=value,longitude=5))

    def start_forecast_server(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "champion.json"
        self.server = mobile.Server(0, self.path, COAST)
        worker = Thread(target=self.server.serve_forever)
        worker.start()
        self.addCleanup(worker.join)
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)

    def publish(self, **fields):
        stage = self.path.with_suffix(".tmp")
        stage.write_text(json.dumps(dict(self.grid, **fields)))
        stage.replace(self.path)

    def post(self, body=None, version=2, **headers):
        conn = HTTPConnection(*self.server.server_address, timeout=2)
        try:
            route = "/api/forecast" if version == 1 else "/api/forecast?version=2"
            conn.request("POST", route, json.dumps({"place": "home"} if body is None else body),
                         {"Content-Type": "application/json", **headers})
            response = conn.getresponse()
            return response.status, json.loads(response.read())
        finally:
            conn.close()

    def test_browser_requires_a_peak_rate_legend(self):
        self.start_forecast_server()
        self.publish()
        for version in (1, 2):
            for header in ({"Origin": "https://example.org"}, {"Sec-Fetch-Site": "same-origin"}):
                status, error = self.post(version=version, **header)
                self.assertEqual(status, 409)
                self.assertIn("Reload", error["error"]["message"])
                self.assertEqual(self.post(version=version, **header, **{"X-Rain-Scale": "peak3-v1"})[0], 409)
                self.assertEqual(self.post(version=version, **header, **{"X-Rain-Scale": "peak3-v2"})[0], 200)

    def test_legacy_station_file_cannot_bypass_champion(self):
        self.start_forecast_server()
        self.path.with_name("coast.json").write_text(json.dumps(dict(
            issue_time=self.issue, station="coast", model="coast_motion_25_v1",
            leads=[dict(lead_minutes=h, model="coast_motion_25_v1", wet_probability=.9)
                   for h in (15, 30, 60)])))
        status, pair = self.post()
        self.assertEqual(status, 503)
        self.assertEqual([pair[k]["reason"] for k in ("grid", "coast")], ["missing", "missing"])
        self.assertEqual(self.post(version=1)[0], 503)
        self.publish()
        status, pair = self.post()
        self.assertEqual(status, 200)
        self.assertEqual(pair["coast"]["reason"], "missing")
        self.assertNotIn("model", pair["coast"])
        self.assertEqual(pair["grid"]["model"], pair["model"])
        self.assertEqual(pair["grid"]["forecasts"][1]["rain_threshold"],
                         mobile.POLICY["grid"]["thresholds"]["15"])
        self.assertIsNone(self.post(version=1)[1]["coast"])
        self.assertEqual(self.post({"latitude": "bad", "longitude": 5})[0], 400)

    def test_single_snapshot_drives_both_apis_and_omits_diagnostics(self):
        self.start_forecast_server()
        self.publish(coast_cell=[1, 1], published_at=self.issue + 12, input_health={"private": "ignored"})
        with patch.object(mobile.time, "time", return_value=self.issue + 60):
            status, pair = self.post()
            self.assertEqual((status, pair["model"]), (200, MODEL))
            status, legacy = self.post(version=1)
            self.assertEqual(status, 200)
            self.assertNotIn("intermediate", legacy)
            self.assertEqual(len(pair["grid"]["intermediate"]), 9)
            self.assertEqual(legacy["forecasts"], pair["grid"]["forecasts"])
            self.assertEqual(legacy["coast"]["forecasts"], pair["coast"]["forecasts"])
            self.assertNotIn("input_health", json.dumps([legacy, pair]))
            self.assertEqual(pair["grid"]["model"], MODEL)
            self.assertEqual(pair["coast"]["model"], MODEL)
            self.assertEqual(pair["coast"]["station"], "coast")
            for product in ("grid", "coast"):
                self.assertEqual(pair[product]["published_at"], mobile.utc(self.issue + 12))
            self.assertEqual(len(pair["coast"]["forecasts"]), 3)
            for point, station in zip(legacy["forecasts"][1:], pair["coast"]["forecasts"]):
                self.assertAlmostEqual(1 - point["probabilities"][0], station["wet_probability"])
                for key in ("lead_minutes", "target_at", "rain_threshold", "rain_signal"):
                    self.assertEqual(point[key], station[key])
            status, pair = self.post({"latitude": 0, "longitude": 8})
            self.assertEqual((status, pair["grid"]["reason"], pair["coast"]["status"]),
                             (200, "outside_coverage", "fresh"))

    def test_unsupported_revision_wrong_cell_and_future_publication_reject_both_views(self):
        self.start_forecast_server()
        self.publish(coast_cell=[1, 1])
        self.assertEqual(self.post()[0], 200)
        for fields in [dict(model="tel_aviv_unified_v1"), dict(model="regional_phase64_horizons"),
                       dict(coast_cell=[0, 0]),
                       dict(published_at=self.issue + 120)]:
            with self.subTest(fields=fields), patch.object(mobile.time, "time", return_value=self.issue + 60):
                self.publish(**fields)
                status, pair = self.post()
                self.assertEqual(status, 503)
                self.assertEqual([pair[k]["reason"] for k in ("grid", "coast")], ["invalid"] * 2)
                self.assertEqual(self.post(version=1)[0], 503)
        self.path.write_text('{"model":"obsolete",' + json.dumps(self.grid)[1:])
        self.assertEqual(self.post()[0], 503)
        self.publish(coast_cell=[1, 1])
        self.assertEqual(self.post()[0], 200)

    def test_concurrent_reads_require_no_provider_and_never_mix_revisions(self):
        self.start_forecast_server()
        self.publish(coast_cell=[1, 1])
        connect = socket.socket.connect

        def local_connect(client, address):
            self.assertEqual(address, self.server.server_address)
            return connect(client, address)

        with patch.object(socket.socket, "connect", local_connect), ThreadPoolExecutor(10) as pool:
            pending = [pool.submit(self.post) for _ in range(20)]
            self.publish(**dict(snapshot(self.issue - 300), coast_cell=[1, 1]))
            pending.extend(pool.submit(self.post) for _ in range(20))
            for future in pending:
                status, pair = future.result()
                self.assertEqual(status, 200)
                self.assertEqual(pair["grid"]["issued_at"], pair["coast"]["issued_at"])
        self.assertEqual(self.post()[1]["grid"]["issued_at"], mobile.utc(self.issue - 300))

    def test_one_issue_with_shorter_fused_lifetime(self):
        self.start_forecast_server()
        self.publish(coast_cell=[1, 1])
        for age, nearby, fused in ((360, "fresh", "fresh"), (361, "delayed", "delayed"),
                                   (899, "delayed", "delayed"), (900, "delayed", "unavailable"),
                                   (1800, "unavailable", "unavailable")):
            with self.subTest(age=age), patch.object(mobile.time, "time", return_value=self.issue + age):
                status, pair = self.post()
                self.assertEqual(status, 503 if fused == "unavailable" else 200)
                self.assertEqual(pair["grid"]["status"], fused)
                self.assertEqual(pair["coast"]["status"], fused)
                status, pair = self.post({"latitude": NEIGHBOR[0], "longitude": NEIGHBOR[1]})
                self.assertEqual(status, 503 if nearby == "unavailable" else 200)
                self.assertEqual(pair["grid"]["status"], nearby)
                self.assertEqual(pair["coast"]["status"], fused)
                for k in ("grid", "coast"):
                    self.assertEqual(pair[k]["issued_at"], mobile.utc(self.issue))
                    if pair[k]["status"] == "unavailable":
                        self.assertEqual(pair[k]["forecasts"], [])
                        self.assertEqual(pair[k]["reason"], "expired")

    def test_history_http(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)/"grid.json"
            server = mobile.Server(0, path, COAST)
            thread = Thread(target=server.serve_forever)
            thread.start()
            def get(route):
                conn = HTTPConnection(*server.server_address, timeout=2)
                try:
                    conn.request("GET", route)
                    response = conn.getresponse()
                    return response.status, json.loads(response.read())
                finally:
                    conn.close()
            try:
                route = "/api/history?start=2026-12-02&end=2026-12-02"
                self.assertEqual(get("/api/history?end=2026-12-02")[0], 400)
                self.assertEqual(get(route + "&start=2026-12-03")[0], 400)
                self.assertEqual(get(route)[0], 503)
                with patch.object(mobile.history,"query",return_value={"frames":[]}) as query:
                    self.assertEqual(get(route), (200, {"frames":[]}))
                    query.assert_called_once_with(path.with_name("history.sqlite3"), "2026-12-02", "2026-12-02")
            finally:
                server.shutdown()
                server.server_close()
                thread.join()

    def test_http_home_current_and_missing_snapshot(self):
        self.start_forecast_server()
        self.assertEqual(self.post(version=1)[0], 503)
        self.publish()
        self.assertEqual(self.post(version=1)[1]["place"], "home")
        current = {"latitude": COAST[0], "longitude": COAST[1]}
        self.assertEqual(self.post(current, version=1)[1]["place"], "current")
        self.assertEqual(self.post({"latitude": 0, "longitude": 8}, version=1)[0], 422)
        self.assertEqual(self.post({"place": "somewhere"}, version=1)[0], 400)


if __name__ == "__main__":
    unittest.main()
