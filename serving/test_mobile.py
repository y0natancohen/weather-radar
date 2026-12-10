from http.client import HTTPConnection
import json
from pathlib import Path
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
