import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import export_live
import numpy as np
from challenger import auxiliary, forecast, load_fit
from check_live import FORWARD_START, run
from replay import forecasts, physical_features
from source_store import Record, SourceStore


class ChallengerTest(unittest.TestCase):
    def packet(self):
        return {
            "champion": {
                "model": auxiliary.CHAMPION,
                "probability": {str(h): 0.2 for h in (15, 30, 60)},
            },
            "features": {
                str(h): physical_features({"airport_rh": 80, "nwp_0": 3})
                for h in (15, 30, 60)
            },
        }

    def test_standalone_matches_replay(self):
        fixture = self.packet()
        active = {"15": False, "30": True, "60": True}
        output = forecast(fixture, active, load_fit())
        cases = [(0, int(h), 0, a, 0.2, 0.2, fixture) for h, a in active.items()]
        expected = forecasts(
            cases, json.loads(Path(__file__).with_name("fit.json").read_text())
        )["full"]
        np.testing.assert_allclose(list(output.values()), expected, rtol=0, atol=1e-14)
        self.assertEqual(output["15"], 0.2)

    def test_prospective_window_and_missing_fallback(self):
        t = FORWARD_START
        record = {
            "at": t + 30,
            "model": auxiliary.CHAMPION,
            "leads": [[h, 0.2, True] for h in (15, 30, 60)],
        }
        data = {
            "as_of": t + 2 * 86400,
            "production": {str(t): record, str(t - 300): record},
            "features": {},
            "rain": {},
            "final_labels": {f"{t}/15": 1},
        }
        score = run(data, True)
        self.assertEqual(
            (
                score["issued_slots"],
                score["all"]["rows"],
                score["all"]["wet"],
                score["all"]["fallback"],
            ),
            (1, 1, 1, 1),
        )
        self.assertEqual(score["all"]["brier"], {})
        for lead in (30, 60):
            data["final_labels"][f"{t}/{lead}"] = 1
        scores = run(data, True)["all"]["brier"]
        self.assertEqual(scores["candidate"], scores["champion"])
        self.assertEqual(scores["unshrunk"], scores["champion"])
        data["final_labels"] = {}
        self.assertEqual(run(data, True)["all"]["rows"], 0)

    def test_source_units(self):
        got = physical_features(
            {"sonde_u": 3, "sonde_v": 4, "sonde_rh": 80, "nwp_5": 5, "airport_rain": 0}
        )
        self.assertEqual(got["sounding"], [0.8, 0.25])
        self.assertEqual(got["gfs"][5], 1.0)
        self.assertIsNone(got["gfs"][0])
        self.assertEqual(got["metar"][3], 0.0)

    def test_history_keeps_frozen_verification_vintage(self):
        t = 1760000400
        end = t + 20 * 60
        freeze = auxiliary.p.label_freeze(end)
        with TemporaryDirectory() as tmp:
            store = SourceStore(Path(tmp))
            store.save_issue(
                "production_coast",
                t,
                {
                    "issue_time": t,
                    "station": "coast",
                    "archived_at": t + 10,
                    "model": auxiliary.CHAMPION,
                    "leads": [
                        {"lead_minutes": 15, "wet_probability": 0.4, "active": True}
                    ],
                },
            )
            store.put(
                "coast_minute",
                [Record("299", s, 0) for s in range(end - 540, end + 1, 60)],
                received=end + 600,
            )
            store.put("coast_minute", [Record("299", end, 1)], received=freeze + 3600)
            saved = export_live.export(store.dbpath)
            self.assertEqual(saved["rain"][end], 1)
            self.assertEqual(saved["final_labels"][f"{t}/15"], 0)
