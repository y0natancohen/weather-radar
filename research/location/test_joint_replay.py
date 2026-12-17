import unittest
from unittest.mock import Mock, patch

import joint_replay
import location_predictor as lp
import numpy as np
import test_location_predictor as fixture


class JointTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixture.LocationTest.setUpClass()
        cls.inputs = fixture.LocationTest.inputs
        cls.issue = fixture.LocationTest.issue
        cls.coast = joint_replay.station(cls.issue, [0.6, 0.4, 0.2])
        forest = Mock()
        forest.predict_proba.side_effect = lambda x: np.tile([0.5, 0.5], (len(x), 1))
        cls.predictor = lp.LocationPredictor(fixture.LocationTest.model, forest=forest)

    def test_requires_same_issue_and_model(self):
        for bad in (
            None,
            dict(self.coast, model="wrong"),
            dict(self.coast, published_at=self.issue + 3),
            joint_replay.station(self.issue - 300, [0.4, 0.4, 0.4]),
        ):
            with self.assertRaises(ValueError):
                self.predictor.predict(self.inputs, bad, self.issue + 1)

    def test_joint_signal_policy_and_coast_identity(self):
        now = self.issue + 1
        with patch.object(lp.gps_model, "predict", fixture.forecasts):
            result = self.predictor.predict(self.inputs, self.coast, now)
        site = lp.weather.SITES["coast"]
        rows = self.predictor.lookup(result, *site, now)
        self.assertTrue(
            all(
                "rain_threshold" not in row and "rain_signal" not in row for row in rows
            )
        )
        with self.assertRaises(ValueError):
            fixture.LocationTest.candidate.lookup(result, *site, now)
        x, _ = lp.CONFIG["station"] - lp.radar.ORIGIN
        location = (x + np.arange(4)) / 128 + 0.125
        expected = 0.9 * location + 0.05
        expected[1:] = 0.75 * expected[1:] + 0.25 * np.array([0.6, 0.4, 0.2])
        np.testing.assert_allclose([1 - r["probabilities"][0] for r in rows], expected)
        self.assertTrue(all(np.isclose(sum(r["probabilities"]), 1) for r in rows))
