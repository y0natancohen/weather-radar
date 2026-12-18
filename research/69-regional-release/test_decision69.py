import unittest
from unittest.mock import patch

import decision69 as d
import numpy as np


class RegionalDecisionTest(unittest.TestCase):
    def test_exact_release_and_prior_policy(self):
        previous = d.read(d.HERE.parent / "unified/thresholds-v4.json")
        policy = d.release()
        self.assertEqual(policy, d.read(d.HERE.parent / "unified/thresholds-v5.json"))
        self.assertEqual(policy["coast"]["thresholds"], previous["coast"]["thresholds"])
        self.assertEqual(policy["coast"]["predictor"], "station_grid_v5")
        self.assertEqual(policy["grid"]["model"], "regional_transitions_v1")
        for h in ("0", "60"):
            self.assertEqual(
                policy["grid"]["thresholds"][h], previous["grid"]["thresholds"][h]
            )
        self.assertEqual(policy["grid"]["thresholds"]["15"], 0.3010741730082093)
        self.assertEqual(policy["grid"]["thresholds"]["30"], 0.15644919597714851)

    def test_point_and_grid_agree_at_inclusive_cutoff(self):
        for h, cutoff in ((15, 0.3010741730082093), (30, 0.15644919597714851)):
            with np.load(d.HERE / f"lead{h}.npz") as data:
                index = np.flatnonzero(data["candidate"] == cutoff)[0]
                row = data["features"][index]
                base = data["current"][index]
            for size in (1, 2, 62 * 62):
                x = np.tile(row, (size, 1))
                actual = (
                    d.transitions.blend15(base, d.transitions.neural_probability(x))
                    if h == 15
                    else d.transitions.conditional(x)
                )
                self.assertTrue((actual >= cutoff).all())
                np.testing.assert_allclose(actual, cutoff, rtol=0, atol=1e-14)

    def test_horizon_specific_extension(self):
        extra = {"issue": np.array([300, 600, 900]), "readings": np.zeros((3, 3, 5))}
        extra["readings"][1, 0, :] = 0.1
        extra["readings"][2, 2, -1] = np.nan
        np.testing.assert_array_equal(
            d.eligible_extension(extra, 0, 600), [False, False, True]
        )
        np.testing.assert_array_equal(
            d.eligible_extension(extra, 2, 300), [False, True, False]
        )
        extra["readings"][0, 1, 1] = -1
        with self.assertRaisesRegex(ValueError, "Invalid receipt reading"):
            d.eligible_extension(extra, 1, 300)
        with self.assertRaisesRegex(ValueError, "Unordered receipt"):
            d.eligible_extension(dict(extra, issue=np.array([300, 300, 900])), 0, 300)

    def test_completed_boundary_windows_are_scored(self):
        for h in (15, 30):
            with np.load(d.HERE / f"lead{h}.npz") as panel:
                extension = panel["split"] == "extension"
                self.assertEqual(int(extension.sum()), 90)
                np.testing.assert_array_equal(
                    panel["issue"][extension][-2:], [1797577200, 1797578400]
                )
                np.testing.assert_array_equal(panel["readings"][extension][-2:], np.zeros((2, 5)))
                np.testing.assert_array_equal(
                    panel["issue"][extension][:2], [1797495000, 1797495900]
                )
                if h == 15:
                    np.testing.assert_array_equal(
                        panel["readings"][extension][0], [0.1, 0.3, 0.3, 0.1, 0.1]
                    )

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
