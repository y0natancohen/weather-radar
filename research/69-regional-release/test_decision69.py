import unittest
from unittest.mock import patch

import decision69 as d
import numpy as np


class RegionalDecisionTest(unittest.TestCase):
    def test_exact_release_and_prior_policy(self):
        previous = d.read(d.HERE.parent / "unified/thresholds-v4.json")
        policy = d.release()
        self.assertEqual(policy, d.read(d.ROOT / "serving/thresholds.json"))
        self.assertEqual(policy["coast"]["thresholds"], previous["coast"]["thresholds"])
        self.assertEqual(policy["coast"]["predictor"], "station_grid_v5")
        self.assertEqual(policy["grid"]["model"], "regional_transitions_v1")
        for h in ("0", "60"):
            self.assertEqual(
                policy["grid"]["thresholds"][h], previous["grid"]["thresholds"][h]
            )
        self.assertEqual(policy["grid"]["thresholds"]["15"], 0.30107417300820927)
        self.assertEqual(policy["grid"]["thresholds"]["30"], 0.15644919597714851)

    def test_invalid_receipt_rejected(self):
        with np.load(d.HERE / "lead15.npz") as data:
            original = dict(data)
        for k, i, v in (
            ("issue", -1, original["issue"][-2]),
            ("readings", (-1, 0), np.nan),
            ("split", -1, "validation"),
            ("weight", -1, 2),
            ("candidate", -1, 0.99),
            ("features", (-1, 1), np.nan),
            ("current", 0, 1.1),
        ):
            changed = original[k].copy()
            changed[i] = v
            with self.subTest(field=k), self.assertRaises((ValueError, AssertionError)):
                d.evaluate(15, {**original, k: changed})

    def test_drift_and_ties_fail(self):
        for loss in (0.1, 0.11, float("nan")):
            with self.assertRaisesRegex(ValueError, "did not win"):
                d.require_win({"candidate": {"brier": loss}, "current": {"brier": 0.1}})
        with (
            patch.object(d, "policy", return_value=({}, {})),
            self.assertRaisesRegex(ValueError, "receipt differs"),
        ):
            d.release()

    def test_weighted_comparison_and_threshold(self):
        probability = np.array([0.5, 0.5, 0.2])
        wet = np.array([True, False, False])
        w = np.array([3, 1, 1])
        self.assertAlmostEqual(d.score(probability, wet, w), 0.208)
        pairs = d.pairs(wet, w, probability)
        self.assertEqual(d.best_threshold(pairs), 0.5)
        self.assertEqual(d.counts(pairs, 0.5)["tp"], 3)
