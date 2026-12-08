import unittest
from datetime import date

import numpy as np

from judge_point import gain_intervals, summarize, gate


class PointScoresTest(unittest.TestCase):
    def test_outcome_strata_preserve_dry_weight(self):
        rows = [
            (date(2026, 2, 1), 1, 1, True, 0.10, 0.05, 0.2),
            (date(2026, 2, 2), 0, 30, False, 0.10, 0.05, 0.01),
        ]
        scores, bins = summarize(rows)
        self.assertAlmostEqual(
            scores["models"]["finalist"]["brier"], (0.8**2 + 30 * 0.01**2) / 31
        )
        self.assertEqual(scores["models"]["finalist"]["wet_hits"], 1)
        self.assertEqual(scores["models"]["reference"]["weighted_false_alarms"], 30)
        self.assertEqual(sum(v["weight"] for v in bins if v["model"] == "finalist"), 31)

    def test_calendar_blocks_resample_within_each_period(self):
        one = np.array([[1, 0.5, 0.5, 0.25], [1, 0.5, 0.5, 0.25]])
        two = np.array([[1, 0.75, 0.75, 0.25]])
        g = gain_intervals([one, two])["reference"]
        self.assertAlmostEqual(g["brier_gain"], 1 / 3)
        np.testing.assert_allclose(g["ci"], [1 / 3, 1 / 3])

    def test_pooled_improvement_requires_each_panel(self):
        det = lambda a: {
            "10": {
                "15": {
                    "gains": {
                        "reference": {"ci": [0.01, 0.02], "brier_gain": a},
                        "climatology": {"brier_gain": 0.02},
                    }
                }
            }
        }
        self.assertEqual(
            gate(dict(february=det(-0.1), november=det(0.2), pooled=det(0.1)))[
                "verdict"
            ],
            "HOLD",
        )


if __name__ == "__main__":
    unittest.main()
