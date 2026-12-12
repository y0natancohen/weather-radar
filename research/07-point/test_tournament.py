import unittest
import numpy as np
from tournament import fit, predict, spec, HORIZONS, AGES


class ProbabilityFitTests(unittest.TestCase):
    def test_weighted_minute_frequency_and_separate_horizons(self):
        rows = [
            dict(
                split="train",
                horizon=h,
                age=a,
                lead=h + a,
                features={"growth": p},
                w=w,
                y=y,
            )
            for h in HORIZONS
            for a in AGES
            for p, w, y in [(0.0, 30, 0), (1.0, 1, 1), (1.0, 1, int(h == 5))]
        ]
        model = fit(rows, spec("climatology", []))
        p = predict(rows, model)
        np.testing.assert_allclose(
            p, [((1 + (r["horizon"] == 5)) / 32) for r in rows], atol=1e-5
        )
        model = fit(rows, spec("monotone", ["growth"], objective="monotone"))
        q = predict(rows, model)
        self.assertTrue(np.all((q >= 0) & (q <= 1)))
        self.assertLess(q[0], q[1])


if __name__ == "__main__":
    unittest.main()
