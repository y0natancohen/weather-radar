import unittest

import numpy as np
from offgrid_model import intervals


class PhaseIntervalTests(unittest.TestCase):
    def test_duplicate_phase_queries_do_not_narrow_intervals(self):
        import datetime

        rows = [
            {
                "split": "february",
                "day": datetime.date(2026, 2, d),
                "y": int(d % 3 == 0),
                "w": 1,
            }
            for d in range(1, 29)
        ]
        base = np.full(len(rows), 0.1)
        model = np.full(len(rows), 0.09)
        simple = intervals(rows, base, model)
        repeated = intervals(
            [r for r in rows for _ in range(5)], np.repeat(base, 5), np.repeat(model, 5)
        )
        np.testing.assert_allclose(simple["ci"], repeated["ci"])
        self.assertAlmostEqual(simple["brier_gain"], repeated["brier_gain"])


if __name__ == "__main__":
    unittest.main()
