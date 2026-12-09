"""Guard comparable populations and the asymmetric effect of uneven station coverage."""

import unittest

import numpy as np
from common import summary
from e08 import future_echo


class EvaluationTests(unittest.TestCase):
    def test_balanced_site_leads_and_radar_gate(self):
        rows = np.array(
            [
                [20, 0, 15, 0, 1, 1],
                [21, 0, 15, 0, 1, 1],
                [22, 1, 30, 1, 1, 1],
                [23, 1, 30, 0, 0, 0],
            ]
        )
        result = summary(rows, np.zeros(len(rows)))
        self.assertAlmostEqual(result["active"]["brier"], 0.5)
        self.assertAlmostEqual(result["all"]["brier"], 0.25)
        self.assertEqual(result["active"]["cases"], 3)
        self.assertEqual(result["all"]["cells"], 2)

    def test_unobserved_forecasts_cannot_silently_change_denominator(self):
        rows = np.array([[10, 0, 15, 1, 1, 1]])
        with self.assertRaises(ValueError):
            summary(rows, [np.nan])

    def test_auxiliary_target_uses_both_future_scans(self):
        rows = np.array([[10, 0, 15, 1, 1, 1], [20, 0, 30, 0, 1, 1]])
        radar = np.full((40, 1, 2), np.nan)
        radar[10, 0, 1] = 1
        radar[13:15, 0, 1] = [0, 0.2]
        radar[26, 0, 1] = 0.6
        valid, wet = future_echo(radar, rows)
        np.testing.assert_equal(valid, [True, False])
        self.assertTrue(wet[0])
