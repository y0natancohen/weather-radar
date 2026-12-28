from __future__ import annotations

import unittest
from unittest.mock import patch

import echo73 as echo
import numpy as np


class EchoStudy(unittest.TestCase):
    def setUp(self):
        self.observed = np.zeros((13, 82, 82), np.uint8)
        self.observed[:, 39:43, 20:61] = 10
        self.p = (self.observed > 0).astype(np.float32)
        self.mask = np.ones((2, 13), bool)
        self.group = np.array([12, 13])

    def test_perfect_and_missed_with_common_origins(self):
        perfect = echo.score(self.p, self.observed, self.observed)
        blank = echo.score(self.p * 0, self.observed * 0, self.observed)
        rows = np.stack([np.stack([perfect, blank])] * 2)
        rows[0, :, 1] = np.nan
        self.mask[0, 1] = False
        result = echo.summarize(["combined", "blank"], rows, self.mask, self.group)
        self.assertEqual(result["origins"]["5"], 1)
        self.assertEqual(result["fully_matched"], 1)
        self.assertEqual(result["supported_storms"], 1)
        correct = result["scores"]["combined"]
        self.assertEqual(correct["means"]["fss"], 1.0)
        self.assertEqual(correct["means"]["brier"], 0.0)
        self.assertEqual(result["scores"]["blank"]["vs_combined"]["gain"], -1.0)

    def test_blank_is_different_from_missing(self):
        self.observed[1] = 255
        self.observed[2] = 0
        stats = echo.score(self.p, self.p * 10, self.observed)
        self.assertTrue(np.isnan(stats[1]).all())
        self.assertEqual(echo.measures(stats[2], 1)["fss"], 0.0)
        rows = np.broadcast_to(stats, (2, 2, 13, echo.SIZE))
        with self.assertRaisesRegex(ValueError, "same support"):
            echo.grouped_stats(rows, self.mask, self.group)

    def test_mismatched_truth_rejected(self):
        good = echo.score(self.p, self.observed, self.observed)
        bad = echo.score(self.p, self.observed, self.observed * 0)
        rows = np.stack([np.stack([good, bad])] * 2)
        with self.assertRaises(AssertionError):
            echo.grouped_stats(rows, self.mask, self.group)

    def test_bootstrap_groups_do_not_split_storm_across_gaps(self):
        times = [1000, 1050, 2000]
        index = {t: {"active": t in times} for t in range(1000, 2005, 5) if t != 1010}
        result = echo.classify(index, np.array(times) * 60)
        self.assertEqual(result[0], result[1])
        self.assertNotEqual(result[0], result[2])

    def test_parity_requires_all_reference_leads(self):
        scores = echo.REFERENCE["scores"].copy()
        scores["frozen"] = scores.pop("dual")
        counts = dict(zip(("15", "30", "60"), echo.REFERENCE["origins"], strict=True))
        result = {"scores": scores, "origins": counts}
        echo.parity(result)
        counts["60"] -= 1
        with self.assertRaisesRegex(ValueError, "verification count"):
            echo.parity(result)

    def test_dual_cutoff_does_not_change_continuous_error(self):
        coverage = (self.p * 0.35)[None]
        coverage[:, 1] = 0.30 * self.p[1]
        models = {"frozen": {"cut": 0.34}, "dense": {}}
        with patch("dual73.predict", return_value=coverage):
            x = np.zeros((13, 82, 82, 15), np.uint8)
            actual = echo.dual_scores(x, self.observed, models)
            common = echo.dual_scores(x, self.observed, models, common_cut=True)
        np.testing.assert_array_equal(
            actual[..., echo.receipts.fields.LOSS],
            common[..., echo.receipts.fields.LOSS],
        )
        self.assertEqual(echo.measures(actual[0, 0], 1)["fss"], 1.0)
        self.assertEqual(echo.measures(common[0, 0], 1)["fss"], 0.0)
        self.assertEqual(actual.shape, (4, 13, echo.SIZE))
        for k in (0, 1):
            np.testing.assert_array_equal(
                actual[k, [0, 3, 6, 12]], actual[k + 2, [0, 3, 6, 12]]
            )
            self.assertEqual(echo.measures(actual[k, 1], 1)["fss"], 0.0)
            self.assertEqual(echo.measures(actual[k + 2, 1], 1)["fss"], 1.0)
            self.assertGreater(echo.measures(actual[k, 0], 1)["brier"], 0.0)
