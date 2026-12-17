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


def snapshot(issue):
    return dict(version=1, issue_time=issue, scan_time=issue-600,
                grid=dict(width=2, height=2, x0=49, y0=49, image_size=100,
                          west=0, east=10, south=-5, north=5),
                leads=[dict(minutes=h, target_time=issue+60*h, experimental=h!=15,
                            wet_shares=[.1,.2,.3,.4], wet_probability=[[.1,.2],[.3,p]])
                       for h,p in [(0,.3),(15,.1),(30,.2),(60,.4)]])


class MobileForecastTest(unittest.TestCase):
    def setUp(self):
        self.issue = int(time.time()/300)*300
        self.grid = snapshot(self.issue)

    def test_thresholds_require_a_matching_model_and_include_equality(self):
        model = "regional_phase59_smooth"
        self.assertEqual(mobile.decision("grid", "regional_phase59", 0, 1.), {})
        self.assertEqual(mobile.decision("grid", "different", 0, 1.), {})
        for lead in (0, 15, 30, 60):
            t = mobile.DECISIONS["grid"]["thresholds"][str(lead)]
            self.assertTrue(mobile.decision("grid", model, lead, t)["rain_signal"])
            self.assertFalse(mobile.decision("grid", model, lead, t-1e-8)["rain_signal"])
        self.grid["model"] = model
        rows = mobile.forecast(self.grid, (0, 5), "home", self.issue)["forecasts"]
        self.assertTrue(rows[0]["rain_signal"])
        self.assertEqual(rows[0]["probabilities"][0], .7)

    def test_coast_cutoffs_only_apply_to_the_selected_policy(self):
        for lead in (15, 30, 60):
            threshold = mobile.DECISIONS["coast"]["thresholds"][str(lead)]
            self.assertEqual(mobile.decision("coast", "coast_phase51_full_strength", lead, 1.), {})
            self.assertTrue(mobile.decision("coast", "coast_motion_25_v1", lead, threshold)["rain_signal"])
            self.assertFalse(mobile.decision("coast", "coast_motion_25_v1", lead, threshold-1e-8)["rain_signal"])

    def test_cell_specific_intensity(self):
        self.grid["leads"][0]["wet_shares"] = [[[1,0,0,0], [0,1,0,0]], [[0,0,1,0], [0,0,0,1]]]
        result = mobile.forecast(self.grid, (0,5), "home", self.issue)
        self.assertEqual(result["forecasts"][0]["probabilities"], [.7,0,0,0,.3])

    def test_coast_uses_its_own_clock_and_station(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)/"coast.json"
            self.assertIsNone(mobile.coast_forecast(path, self.issue))
            model = "coast_learned_eight_group_blend"
            leads = [dict(model=model, lead_minutes=h, wet_probability=0.21) for h in (15,30,60)]
            path.write_text(json.dumps(dict(issue_time=self.issue, model=model, station="coast", leads=leads)))
            result = mobile.coast_forecast(path, self.issue+30)
            self.assertEqual(result["forecasts"][0]["target_at"], mobile.utc(self.issue+900))
            self.assertIsNone(mobile.coast_forecast(path, self.issue+900))

    def test_phase51_coast_snapshot_requires_consistent_model(self):
        model = "coast_phase51_full_strength"
        leads = [dict(model=model, lead_minutes=h, wet_probability=.2) for h in (15, 30, 60)]
        data = dict(issue_time=self.issue, station="coast", model=model, leads=leads)
        self.assertEqual(mobile.coast_rows(data)["model"], model)
        leads[1]["model"] = "coast_learned_eight_group_blend"
        with self.assertRaises(ValueError):
            mobile.coast_rows(data)

    def test_point_projection_and_probability_order(self):
        result = mobile.forecast(self.grid, (0,5), "home", self.issue+60)
        self.assertEqual(result["classes"], ["dry","very light","light","moderate","heavy"])
        self.assertEqual(result["status"], "fresh")
        self.assertEqual([r["lead_minutes"] for r in result["forecasts"]], [0,15,30,60])
        for row,wet in zip(result["forecasts"],(.3,.1,.2,.4)):
            self.assertAlmostEqual(sum(row["probabilities"]),1)
            self.assertAlmostEqual(row["probabilities"][0],1-wet)
            self.assertAlmostEqual(row["probabilities"][-1],wet*.4)
            self.assertEqual(row["experimental"],row["lead_minutes"]!=15)
            self.assertEqual(row["target_at"],mobile.utc(self.issue+row["lead_minutes"]*60))

    def test_stale_and_expiry_preserve_scan_clock(self):
        result=mobile.forecast(self.grid,(0,5),"current",self.issue+400)
        self.assertEqual(result["status"],"stale")
        self.assertEqual(result["issued_at"],mobile.utc(self.issue))
        with self.assertRaises(mobile.APIError) as error:
            mobile.forecast(self.grid,(0,5),"current",self.issue+1800)
        self.assertEqual(error.exception.status,503)

    def test_outside_crop_and_invalid_coordinates(self):
        with self.assertRaises(mobile.APIError) as error:
            mobile.forecast(self.grid,(0,4),"current",self.issue)
        self.assertEqual(error.exception.code,"outside_coverage")
        for value in [True, "5", float("nan"), 100]:
            with self.assertRaises(mobile.APIError):
                mobile.coordinates(dict(latitude=value,longitude=5))

    def test_partial_products_http(self):
        model = "coast_learned_eight_group_blend"
        issue = self.issue
        grid = snapshot(issue)
        grid["published_at"] = issue + 12
        coast = dict(issue_time=issue, published_at=issue+15, station="coast", model=model,
                     leads=[dict(lead_minutes=h, model=model, wet_probability=.4) for h in (15,30,60)])
        with TemporaryDirectory() as folder:
            path = Path(folder) / "grid.json"
            coast_path = path.with_name("coast.json")
            server = mobile.Server(0, path, (0,5))
            worker = Thread(target=server.serve_forever)
            worker.start()

            def post(body=None, version=2):
                conn = HTTPConnection(*server.server_address, timeout=2)
                try:
                    route = "/api/forecast" if version == 1 else "/api/forecast?version=2"
                    conn.request("POST", route, json.dumps({"place": "home"} if body is None else body),
                                 {"Content-Type": "application/json"})
                    response = conn.getresponse()
                    return response.status, json.loads(response.read())
                finally:
                    conn.close()

            try:
                with patch.object(mobile.time, "time", return_value=issue+60):
                    status, pair = post()
                    self.assertEqual(status, 503)
                    self.assertEqual([pair[k]["reason"] for k in ("grid", "coast")], ["missing", "missing"])
                    self.assertIsNone(pair["coast"]["issued_at"])

                    coast_path.write_text(json.dumps(coast))
                    status, pair = post()
                    self.assertEqual(status, 200)
                    self.assertEqual(pair["coast"]["status"], "fresh")
                    self.assertEqual(pair["coast"]["published_at"], mobile.utc(issue+15))
                    self.assertEqual(pair["coast"]["station"], "coast")
                    self.assertEqual(pair["coast"]["forecasts"][0]["target_at"], mobile.utc(issue+900))
                    self.assertEqual(post(version=1)[0], 503)
                    self.assertEqual(post({"latitude": "bad", "longitude": 5})[0], 400)

                    path.write_text(json.dumps(grid))
                    self.assertEqual(post(version=1)[0], 200)
                    status, pair = post({"latitude": 0, "longitude": 8})
                    self.assertEqual((status, pair["grid"]["reason"], pair["coast"]["status"]),
                                     (200, "outside_coverage", "fresh"))
                    connect = socket.socket.connect

                    def local_connect(client, address):
                        self.assertEqual(address, server.server_address)
                        return connect(client, address)

                    with patch.object(socket.socket, "connect", local_connect), ThreadPoolExecutor(10) as pool:
                        pairs = list(pool.map(lambda _: post(), range(20)))
                    self.assertTrue(all(code == 200 and data["grid"]["status"] == data["coast"]["status"] == "fresh"
                                        for code, data in pairs))
                    self.assertEqual(pairs[0][1]["grid"]["published_at"], mobile.utc(issue+12))
                    coast_path.write_text("!")
                    status, pair = post()
                    self.assertEqual((status, pair["grid"]["status"], pair["coast"]["reason"]), (200, "fresh", "invalid"))
                    coast_path.write_text(json.dumps(coast))
                    path.write_text("!")
                    status, pair = post()
                    self.assertEqual((status, pair["coast"]["status"], pair["grid"]["reason"]), (200, "fresh", "invalid"))
                    path.write_text(json.dumps(grid))

                for age, grid_state, coast_state, response_status in (
                    (360, "fresh", "fresh", 200), (361, "delayed", "delayed", 200),
                    (900, "delayed", "unavailable", 200), (1800, "unavailable", "unavailable", 503)
                ):
                    with patch.object(mobile.time, "time", return_value=issue+age):
                        status, pair = post()
                        self.assertEqual((status, pair["grid"]["status"], pair["coast"]["status"]),
                                         (response_status, grid_state, coast_state))
                        for k in ("grid", "coast"):
                            self.assertEqual(pair[k]["issued_at"], mobile.utc(issue))
                            if pair[k]["status"] == "unavailable":
                                self.assertEqual(pair[k]["forecasts"], [])
                                self.assertEqual(pair[k]["reason"], "expired")
            finally:
                server.shutdown()
                server.server_close()
                worker.join()

    def test_history_http(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)/"grid.json"
            server = mobile.Server(0, path, (0, 5))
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
        with TemporaryDirectory() as temp:
            path = Path(temp)/"grid.json"
            server = mobile.Server(0,path,(0,5))
            thread = Thread(target=server.serve_forever)
            thread.start()
            def post(data):
                conn = HTTPConnection(*server.server_address, timeout=2)
                try:
                    conn.request("POST","/api/forecast",json.dumps(data),{"Content-Type":"application/json"})
                    response=conn.getresponse()
                    return response.status,json.loads(response.read())
                finally:
                    conn.close()
            try:
                self.assertEqual(post({"place":"home"})[0],503)
                path.write_text(json.dumps(self.grid))
                self.assertEqual(post({"place":"home"})[1]["place"],"home")
                self.assertEqual(post({"latitude":0,"longitude":5})[1]["place"],"current")
                self.assertEqual(post({"latitude":0,"longitude":8})[0],422)
                self.assertEqual(post({"place":"somewhere"})[0],400)
            finally:
                server.shutdown()
                server.server_close()
                thread.join()


if __name__ == "__main__":
    unittest.main()
