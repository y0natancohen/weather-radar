import json
from http.client import HTTPConnection
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import time
import unittest
from uuid import uuid4

from match_observations import match
import mobile


class ObservationAPITest(unittest.TestCase):
    def test_writes_with_radar_offline_and_private_readback(self):
        with TemporaryDirectory() as temp:
            server = mobile.Server(0, Path(temp) / "missing.json", (32, 35))
            thread = Thread(target=server.serve_forever)
            thread.start()
            try:
                def call(path, body=None, headers=None):
                    conn = HTTPConnection(*server.server_address, timeout=3)
                    try:
                        conn.request("GET" if body is None else "POST", path,
                                     None if body is None else json.dumps(body),
                                     headers or {"Content-Type": "application/json"})
                        response = conn.getresponse()
                        return response.status, json.loads(response.read())
                    finally:
                        conn.close()

                route = "/api/observations"
                self.assertIsNone(call(route + "/status")[1]["latest"])
                tap = dict(id=str(uuid4()), condition="light", location={"place": "home"},
                           observed_at=int(time.time()*1000))
                self.assertEqual(call(route, tap)[1]["receipt"]["condition"], "light")
                self.assertEqual(call(route, tap)[1]["latest"]["id"], tap["id"])
                event = call(route + "/status")[1]["latest"]
                self.assertNotIn("latitude", event)
                self.assertIsNotNone(event["radar_cell"])
                self.assertEqual(call(route, dict(tap, condition="heavy"))[0], 409)
                self.assertEqual(call(route, tap, {"Sec-Fetch-Site": "cross-site"})[0], 403)
                self.assertEqual(call("/api/forecast", {"place": "home"})[0], 503)
                self.assertEqual(call("/api/observation-grid")[1]["image_size"], 940)
                self.assertEqual(len(call("/api/push/key")[1]["public_key"]), 87)
                self.assertEqual(call("/api/push/subscribe", {})[0], 400)
            finally:
                server.shutdown()
                server.server_close()
                thread.join()

    def test_training_joins_target_time_and_cell(self):
        row = dict(valid_from=1000, valid_until=2000, latitude=32, longitude=35,
                   observed_at=1000, id="event", source="eyewitness", condition="light")
        targets = [dict(target_at=t, latitude=32, longitude=lon) for t, lon in
                   [(999, 35), (1000, 35), (1800, 35), (1800, 36), (2000, 35)]]
        self.assertEqual([r["observation_age_ms"] for r in match([row], targets)], [0, 800])
