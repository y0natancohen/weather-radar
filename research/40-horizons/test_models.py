import unittest

import numpy as np

import models
from champion import predict as serving_forecast


class HorizonForecastTest(unittest.TestCase):
    def setUp(self):
        self.x = np.array(
            [
                [0, 0, 0, 0, 0, 61, 0],
                [0.24, 0.11, 0.49, 0, 0.2, 18, 0],
                [0.8, 0.99, 1.0, 0.6, 1.3, 5, 0],
            ]
        )
        self.fitted = {"shared": (0.5 * models.TRANSFER).tolist(), "by_lead": {}}
        for lead in models.HORIZONS:
            occ = models.TRANSFER.copy()
            occ[models.INTENSITY] = 0
            intensity = models.TRANSFER.copy()
            intensity[models.OCCURRENCE] = 0
            self.fitted["by_lead"][str(lead)] = dict(
                specialized=models.TRANSFER.tolist(),
                occurrence_only=occ.tolist(),
                intensity_only=intensity.tolist(),
                block_ensemble=occ.tolist(),
            )

    def test_forecasts_are_distributions_and_baseline_matches_serving(self):
        for lead in models.HORIZONS:
            preds = models.predict(self.fitted, lead, self.x)
            for p in preds.values():
                np.testing.assert_allclose(p.sum(1), 1)
                self.assertTrue((p >= 0).all() and (p <= 1).all())
                np.testing.assert_array_equal(p[0], preds["baseline"][0])
            expected = [
                serving_forecast(models.PARAMETERS[lead], float(v))["probabilities"]
                for v in self.x[:, 0]
            ]
            np.testing.assert_allclose(preds["baseline"], expected)
            np.testing.assert_allclose(
                preds["partial_pool"], (preds["specialized"] + preds["shared"]) / 2
            )
            np.testing.assert_allclose(
                preds["intensity_only"][:, 0], preds["baseline"][:, 0]
            )
            cond = preds["occurrence_only"][:, 1:] / (
                1 - preds["occurrence_only"][:, 0, None]
            )
            np.testing.assert_allclose(
                cond, np.tile(models.PARAMETERS[lead][1], (len(cond), 1))
            )

    def test_transfer_matches_frozen_original(self):
        import sys

        sys.path.insert(0, str(models.HERE.parent / "37-transitions"))
        import compare

        base, delta = models.templates(15, self.x)
        _, historical = compare.forecasts(self.x, base, delta, models.TRANSFER)
        forecasts = models.predict(self.fitted, 15, self.x)
        np.testing.assert_array_equal(forecasts["transfer15"], historical["original"])


if __name__ == "__main__":
    unittest.main()
