import unittest
from copy import deepcopy
from datetime import datetime

import gps_model as ml
import numpy as np
import radar_gps
import weather_gps
from gps_metrics import attainable, metrics, mix, paired
from transfer_gps import transfer


class StudyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.names = [*radar_gps.NAMES, *weather_gps.NAMES]
        cls.issues = np.concatenate(
            [
                int(datetime.fromisoformat(day + "T00:00:00Z").timestamp())
                + 300 * np.arange(12)
                for day in ["2024-12-01", *ml.STARTS]
            ]
        )
        rng = np.random.default_rng(24)
        cls.x = rng.random((len(cls.issues), 4, len(cls.names)))
        cls.y = rng.integers(0, 5, size=(len(cls.issues), 4))
        cls.y[::3] = 0
        cls.y[2, 0] = -1
        cls.model, cls.report, cls.oof = ml.fit(cls.x, cls.y, cls.issues, cls.names)

    def test_forward_only(self):
        for fit, test in ml.folds(self.issues):
            self.assertLess(self.issues[fit].max() + ml.GAP, self.issues[test].min())
        self.assertTrue(np.isnan(self.oof[:12]).all())
        self.assertTrue(np.isfinite(self.oof[12:]).all())
        later = self.y.copy()
        later[-12:] = (later[-12:] + 1) % 5
        _, _, after = ml.fit(self.x, later, self.issues, self.names, only_tracks=True)
        np.testing.assert_array_equal(self.oof, after)

    def test_no_prefit_leakage(self):
        prediction = ml.predict(self.model, self.x)
        np.testing.assert_allclose(prediction.sum(axis=-1), 1)
        other = self.x.copy()
        for key in ("refit", "refit_iso", "refit_motion"):
            other[..., self.names.index(key)] += 100
        np.testing.assert_array_equal(prediction, ml.predict(self.model, other))
        np.testing.assert_allclose(
            1 - prediction[..., 0],
            ml.occurrence(self.model, self.x, controls=True)["trajectory"],
        )

    def test_missing_weather_neutral(self):
        masked = self.x.copy()
        masked[..., self.names.index("metar_available")] = 0
        other = masked.copy()
        other[..., self.names.index("metar_visibility")] = 200
        np.testing.assert_array_equal(
            ml.predict(self.model, masked), ml.predict(self.model, other)
        )

    def test_invalid_fits(self):
        for key in ("scale", "weights", "center"):
            bad = deepcopy(self.model)
            expert = bad["tracks"][ml.EARLY[0]]
            expert[key][0] = 0 if key == "scale" else np.nan
            with self.assertRaises(ValueError):
                ml.predict(bad, self.x)
        bad = deepcopy(self.model)
        bad["names"].reverse()
        with self.assertRaises(ValueError):
            ml.predict(bad, self.x)

    def test_ranked_and_binary_loss(self):
        labels = np.array([[4, 0, 0, -1], [0, 0, 0, 4]])
        p = np.zeros((2, 4, 5))
        p[..., 0] = 1
        result = metrics(labels, p, [0.5] * 4)
        self.assertEqual(result["60"]["n"], 1)
        self.assertEqual(result["60"]["rps"], 1)
        self.assertEqual(result["0"]["brier"], 0.5)
        self.assertEqual(result["0"]["fn"], 1)
        with self.assertRaises(ValueError):
            paired(labels, p, p, np.arange(2), labels)
        with self.assertRaises(ValueError):
            metrics(labels, p * 0.8)

    def test_tied_decisions_move_together(self):
        labels = np.tile(np.array([0, 1, 1])[:, None], (1, 4))
        reference = {str(h): {"fp": 1, "fn": 1} for h in ml.LEADS}
        values = mix(np.full((3, 4), 0.4), np.ones((3, 4, 5)))
        self.assertFalse(attainable(labels, values, reference)["0"]["can_reduce_both"])
        values[0] = [0.9, 0.025, 0.025, 0.025, 0.025]
        self.assertTrue(attainable(labels, values, reference)["15"]["can_reduce_both"])

    def test_transfer(self):
        sites = np.array([[461, 463], [462, 463], [480, 463]])
        p = mix(np.full((2, 3, 4), 0.4), np.ones((2, 3, 4, 5)))
        updated = transfer(p, sites, np.full((2, 3), 0.8), 0.5, 5)
        np.testing.assert_array_equal(p[:, :, 0], updated[:, :, 0])
        np.testing.assert_allclose(updated.sum(axis=-1), 1)
        np.testing.assert_allclose(updated[:, 0, 1:, 0], 0.4)
        self.assertTrue((np.diff(updated[:, :, 1:, 0], axis=1) > 0).all())
        with self.assertRaises(ValueError):
            transfer(p, sites[::-1], np.full((2, 3), 0.8), 0.5, 5)
