import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import export_live
import numpy as np
from challenger import FIT_SHA256, MODEL, auxiliary, forecast, load_fit, production_forecast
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
        full = forecast(fixture, active, load_fit(), full_strength=True)
        unshrunk = forecasts(cases, json.loads(Path(__file__).with_name("fit.json").read_text()))["unshrunk"]
        np.testing.assert_allclose(list(full.values()), unshrunk, rtol=0, atol=1e-14)

    def test_production_snapshot_uses_received_inputs_and_records_fallback(self):
        issue = 1760000400
        snapshot = {
            "model": auxiliary.CHAMPION, "issue_time": issue,
            "leads": [
                {"lead_minutes": h, "active": h != 60, "wet_probability": 0.2,
                 "model": auxiliary.CHAMPION, "lock_sha256": "base-digest"}
                for h in (15, 30, 60)
            ],
        }
        with TemporaryDirectory() as tmp:
            cache = Path(tmp)
            fallback = production_forecast(snapshot, cache)
            self.assertEqual(fallback["model"], auxiliary.CHAMPION)
            self.assertEqual(fallback["leads"], snapshot["leads"])
            self.assertEqual(fallback["phase51"]["fallback_reason"], "auxiliary_cache_missing")
            store = SourceStore(cache)
            first = {"relh": 80, "vsby": 10, "sknt": 5, "rain": 0}
            stamp = issue - 30 * 60
            store.put("metar", [Record("LLBG", stamp, first)], received=issue)
            store.put("metar", [Record("LLBG", stamp, dict(first, relh=99))], received=issue+1)
            out = production_forecast(snapshot, cache)
        meta = out["phase51"]
        self.assertEqual(meta["fit_sha256"], FIT_SHA256)
        self.assertEqual(meta["packet"]["features"]["15"]["metar"][0], 0.8)
        self.assertEqual([ref["received"] for ref in meta["input_revisions"]], [issue])
        self.assertEqual(out["model"], MODEL)
        self.assertEqual([r["model"] for r in out["leads"]], [MODEL] * 3)
        expected = forecast(meta["packet"], meta["active"], load_fit(), full_strength=True)
        self.assertEqual([r["wet_probability"] for r in out["leads"]], list(expected.values()))
        self.assertNotEqual(expected["15"], 0.2)
        self.assertEqual(expected["60"], 0.2)

    def test_prospective_window_and_missing_fallback(self):
        t = FORWARD_START
        record = {
            "at": t + 30,
            "model": auxiliary.CHAMPION,
            "leads": [[h, 0.2, True] for h in (15, 30, 60)],
        }
        data = {
            "target_id": export_live.TARGET,
            "as_of": t + 2 * 86400,
            "production": {str(t): record, str(t - 300): record},
            "features": {},
            "rain": {},
            "final_labels": {f"{t}/15": 1},
        }
        with self.assertRaisesRegex(ValueError, "five-minute"):
            run(dict(data, target_id="historical"), True)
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
        end = t + 17 * 60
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
                [Record("299", s, 0) for s in range(end - 240, end + 1, 60)],
                received=end + 600,
            )
            store.put("coast_minute", [Record("299", end, 1)], received=freeze + 3600)
            saved = export_live.export(store.dbpath)
            self.assertEqual(saved["rain"][end], 1)
            self.assertEqual(saved["final_labels"][f"{t}/15"], 0)
