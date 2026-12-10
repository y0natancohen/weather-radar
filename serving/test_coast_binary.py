import json
import threading
import unittest
from http.server import HTTPServer
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import champion
import coast_binary
import coast_blend


class CoastBinaryTest(unittest.TestCase):
    def test_research_vectors(self):
        fit = coast_binary.load_model()
        examples = [
            (
                15,
                0.31,
                {"rad_near": 0.2, "local_rate": 0, "surface_rh": 75},
                0.29086158446857213,
            ),
            (30, 0, {}, 0.0000010464421586055854),
            (60, 0.87, {"nwp_0": 0.9, "peer_mean30": 0.3}, 0.8581395800174205),
        ]
        for lead, p, features, expected in examples:
            result = coast_binary.predict(fit, lead, p, True, features)
            self.assertAlmostEqual(result["wet_probability"], expected, places=13)
            self.assertTrue(result["correction_applied"])

    def test_quiet_and_missing(self):
        fit = coast_binary.load_model()
        for lead in (15, 30, 60):
            for p in (0, 0.4, 1):
                result = coast_binary.predict(fit, lead, p, False, {})
                self.assertEqual(result["wet_probability"], p)
                self.assertFalse(result["correction_applied"])
        self.assertEqual(
            coast_binary.predict(fit, 15, 0.3, True, {}),
            coast_binary.predict(fit, 15, 0.3, True, {"ir_trend": None}),
        )

    def test_service_routing(self):
        server = HTTPServer(("127.0.0.1", 0), champion.Handler)
        server.model = champion.load_model()
        server.coast_model = coast_binary.load_model()
        server.coast_blend = coast_blend.load_model()
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        base = "http://127.0.0.1:%s" % server.server_port

        def post(path, data):
            request = Request(
                base + path,
                data=json.dumps(data).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urlopen(request, timeout=4) as response:
                return json.load(response)

        try:
            payload = {
                "lead_minutes": 15,
                "reference_wet_probability": 0.31,
                "active": True,
                "features": {"rad_near": 0.2, "local_rate": 0, "surface_rh": 75},
            }
            legacy = post("/predict/coast", payload)
            self.assertEqual(legacy["model"], coast_binary.MODEL)
            self.assertAlmostEqual(legacy["wet_probability"], 0.29086158446857213)
            payload["subsets"] = {"without_coast_surface": {}, "kfar_peers": {}}
            self.assertAlmostEqual(
                post("/predict/coast", payload)["wet_probability"], 0.29197532330911796
            )
            for lead in (15, 30, 60):
                quiet = post(
                    "/predict/coast", dict(payload, lead_minutes=lead, active=False)
                )
                self.assertEqual(quiet["model"], coast_blend.MODEL)
                self.assertEqual(quiet["wet_probability"], 0.31)
            for invalid in (
                {"subsets": {"invalid": {}}},
                {"subsets": {"kfar_peers": {"local_rate": 1}}},
                {"lead_minutes": 16},
                {"active": "false"},
                {"features": {"base_lat": 0}},
                {"features": {"ir_brightness": float("inf")}},
                {"reference_wet_probability": -1},
            ):
                with self.assertRaises(HTTPError) as caught:
                    post("/predict/coast", dict(payload, **invalid))
                self.assertEqual(caught.exception.code, 400)
            self.assertEqual(
                post("/predict", {"growth": 0.1})["classes"], champion.CLASSES
            )
        finally:
            server.shutdown()
            thread.join()
            server.server_close()
