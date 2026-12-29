import json
import math
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import mobile
import predictor
from test_predictor import inputs


CONFIG = dict(predictor.CONFIG, model="near78_half_near", predictor="station_grid_near")


class NearRadarTests(unittest.TestCase):
    def setUp(self):
        self.model = predictor.NearRadarPredictor(CONFIG)
        self.grid, self.coast = inputs()
        self.grid["station_rank_15"] = 4.

    def test_current_policy_rejects_candidate(self):
        with self.assertRaisesRegex(ValueError, "thresholds"):
            predictor.load_predictor(CONFIG)
        self.assertIs(type(predictor.CHAMPION), predictor.StationGridPredictor)
        snapshot = self.model.predict(self.grid, self.coast, 1830)
        with self.assertRaises(ValueError):
            predictor.validate_snapshot(snapshot)
        predictor.validate_snapshot(snapshot, CONFIG)

    def test_matching_policy_selects_candidate(self):
        with patch.dict(predictor.POLICY["coast"], predictor=CONFIG["predictor"]):
            model = predictor.load_predictor(CONFIG)
            self.assertIs(type(model), predictor.NearRadarPredictor)
            predictor.validate_snapshot(model.predict(self.grid, self.coast, 1830), CONFIG)

    def test_no_shared_state_or_private_rank(self):
        original = deepcopy(self.grid)
        first = self.model.predict(self.grid, self.coast, 1830)
        strong = self.model.predict(dict(self.grid, station_rank_15=16.), self.coast, 1830)
        self.assertEqual(first, self.model.predict(self.grid, self.coast, 1830))
        self.assertEqual(self.grid, original)
        self.assertNotIn("station_rank_15", first)
        with self.assertRaisesRegex(ValueError, "Private"):
            predictor.validate_snapshot(dict(first, station_rank_15=0), CONFIG)
        self.assertEqual(first["intermediate"], strong["intermediate"])
        for i, row in enumerate(first["leads"]):
            other = strong["leads"][i]
            if i != 1:
                self.assertEqual(row, other)
            else:
                self.assertEqual(row["wet_probability"], other["wet_probability"])
                self.assertGreater(other["wet_shares"][1][1][-1], row["wet_shares"][1][1][-1])
                self.assertEqual(other["wet_shares"][0], row["wet_shares"][0])

    def test_missing_rank_cannot_be_treated_as_a_clear_scan(self):
        grid, coast = inputs()
        with self.assertRaisesRegex(ValueError, "echo rank"):
            self.model.predict(grid, coast, 1830)
        for rank in (None, True, "2", -1, 17, float("nan"), float("inf")):
            with self.assertRaisesRegex(ValueError, "echo rank"):
                self.model.predict(dict(grid, station_rank_15=rank), coast, 1830)
        old = predictor.CHAMPION.predict(grid, coast, 1830)
        self.assertEqual(old, predictor.CHAMPION.predict(self.grid, coast, 1830))

    def test_absent_or_unmatched_station_keeps_regional_forecast(self):
        for coast in (None, inputs(1500)[1]):
            old = predictor.CHAMPION.predict(self.grid, coast, 1830)
            new = self.model.predict(self.grid, coast, 1830)
            self.assertEqual(new, dict(old, model=CONFIG["model"]))
            self.assertIsNone(new["coast_cell"])

    def test_locked_priors_and_near_tilt(self):
        root = Path(__file__).resolve().parents[1] / "research"
        base = json.loads((root / "76-station-calibration/results.json").read_bytes())["half_shares"]
        fit = json.loads((root / "77-radar-intensity/results.json").read_bytes())["parameters"]["total_projected"]
        self.assertEqual(self.model.station_shares, {int(h): p for h, p in base.items()})
        for rank in (0., 1.25, 16.):
            actual = self.model.shares_for_issue(dict(station_rank_15=rank))[15]
            slope = fit["slopes"][0] * (math.sqrt(rank) - fit["center"][0][0])
            for k in range(3):
                ratio = base["15"][k + 1] / base["15"][k] * math.exp(slope)
                self.assertAlmostEqual(actual[k + 1] / actual[k], ratio)
            self.assertAlmostEqual(sum(actual), 1.)

    def test_phone_interpolates_conditioned_masses_at_all_intermediate_leads(self):
        old = predictor.CHAMPION.predict(self.grid, self.coast, 1830)
        new = self.model.predict(self.grid, self.coast, 1830)
        self.assertEqual(old["leads"][0], new["leads"][0])
        self.assertEqual(old["intermediate"], new["intermediate"])
        anchor = {}
        for row, original in zip(new["leads"], old["leads"]):
            self.assertEqual(row["wet_probability"], original["wet_probability"])
            self.assertEqual(mobile.intensity(row, 0, 0), mobile.intensity(original, 0, 0))
            anchor[row["minutes"]] = [row["wet_probability"][1][1] * q for q in mobile.intensity(row, 1, 1)]
        for row in mobile.intermediate(new, 1, 1, "coast"):
            h = row["lead_minutes"]
            a, b = max(i for i in anchor if i < h), min(i for i in anchor if i > h)
            mix = [(b - h) * x + (h - a) * y for x, y in zip(anchor[a], anchor[b])]
            for value, mass in zip(row["probabilities"][1:], mix):
                self.assertAlmostEqual(value, new["intermediate"][str(h)][1][1] * mass / sum(mix))
