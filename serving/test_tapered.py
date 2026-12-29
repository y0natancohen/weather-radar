import json
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import mobile
import predictor
from test_predictor import inputs


CONFIG = dict(predictor.CONFIG, predictor=predictor.TAPERED, model=predictor.TAPERED_MODEL)
RATES = [[.05, .15, .3, .5], [.1, .5, .2, .2], [.1, .1, .7, .1]]
ROOT = Path(__file__).resolve().parents[1]
MAP = json.loads((ROOT / "research/coast-benchmark/v7-rate-map.json").read_bytes())


class TaperedTest(unittest.TestCase):
    def setUp(self):
        self.grid, self.coast = inputs()
        self.model = predictor.TaperedPredictor(CONFIG)

    def test_factory_requires_matching_policy_and_identity(self):
        with self.assertRaisesRegex(ValueError, "thresholds"):
            predictor.load_predictor(CONFIG)
        with self.assertRaisesRegex(ValueError, "must match"):
            predictor.load_predictor(dict(CONFIG, model=predictor.CONFIG["model"]))
        with self.assertRaisesRegex(ValueError, "must match"):
            predictor.load_predictor(dict(predictor.CONFIG, model=CONFIG["model"]))
        with patch.dict(predictor.POLICY["coast"], predictor=predictor.TAPERED):
            self.assertIsInstance(predictor.load_predictor(CONFIG), predictor.TaperedPredictor)

    def test_rejects_incomplete_or_leaked_rate_inputs(self):
        for bad in (None, RATES[:2], [RATES[0], RATES[1], [1, 0, 1, 0]]):
            with self.assertRaisesRegex(ValueError, "station intensity"):
                self.model.predict(dict(self.grid, station_rate=bad), self.coast, 1850)
        with self.assertRaisesRegex(ValueError, "Private"):
            predictor.CHAMPION.predict(dict(self.grid, station_rate=RATES), self.coast, 1850)

    def test_translation_then_taper_only_for_matched_coast(self):
        for packet in (self.coast, None, inputs(1500)[1]):
            v7 = predictor.CHAMPION.predict(self.grid, packet, 1850)
            grid = dict(self.grid, station_rate=RATES)
            before = deepcopy(grid)
            result = self.model.predict(grid, packet, 1850)
            self.assertEqual(grid, before)
            self.assertNotIn("station_rate", result)
            self.assertEqual(result["intermediate"], v7["intermediate"])
            self.assertEqual(result["coast_cell"], v7["coast_cell"])
            phone = mobile.forecast(result, (32.058, 34.7588), "coast", 1850, timeline=True)
            self.assertEqual(phone["classes"], ["dry", "light", "moderate", "heavy", "violent"])
            for j, row in enumerate(result["leads"]):
                old = v7["leads"][j]
                self.assertEqual(row["wet_probability"], old["wet_probability"])
                h = row["minutes"]
                for x, y in ((1, 1), (0, 0)):
                    prior = mobile.intensity(old, x, y)
                    weight = 15 / h if h and [x, y] == v7["coast_cell"] else 0
                    for k, predicted in enumerate(mobile.intensity(row, x, y)):
                        mapped = sum(s * MAP[str(h)][i+1][k+1] for i, s in enumerate(prior))
                        self.assertAlmostEqual(predicted, (1-weight)*mapped + weight*RATES[j-1][k])

    def test_motion_only_rain_between_dry_anchors_keeps_tapered_shares(self):
        self.grid["leads"][0]["wet_probability"][1][1] = 0
        self.coast["leads"][0]["wet_probability"] = 0
        result = self.model.predict(dict(self.grid, station_rate=RATES), self.coast, 1850)
        phone = mobile.forecast(result, (32.058, 34.7588), "coast", 1850, timeline=True)
        row = phone["intermediate"][0]
        self.assertEqual(row["lead_minutes"], 5)
        self.assertEqual(row["probabilities"][0], .55)
        now = mobile.intensity(result["leads"][0], 1, 1)
        for k, predicted in enumerate(row["probabilities"][1:]):
            self.assertAlmostEqual(predicted, .45 * (2 * now[k] + RATES[0][k]) / 3)
