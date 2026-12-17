import unittest
from unittest.mock import Mock, patch

import numpy as np
import trees


class TreeModelTest(unittest.TestCase):
    def test_exclude_prefit_predictions_and_encode_horizon(self):
        names = ["speed", "refit", "refit_iso", "refit_motion", "gauge_local"]
        x = np.ones((3, 7, 4, len(names)))
        before = trees.design(x, names)
        x[..., 1:4] = np.nan
        after = trees.design(x, names)
        np.testing.assert_array_equal(before, after)
        np.testing.assert_array_equal(after[0, 0, :, -1], [0, 3, 6, 12])
        np.testing.assert_array_equal(after[0, 0, :, 2], [0, 15, 30, 60])
        x[0, 0, 0, 4] = np.nan
        with self.assertRaises(ValueError):
            trees.design(x, names)

    def test_missing_labels_do_not_train_or_count_as_dry(self):
        x = np.zeros((3, 4, 1))
        x[0] = 99
        y = np.tile(np.array([-1, 0, 4])[:, None], (1, 4))
        with patch.object(trees, "estimator") as factory:
            trees.fit("forest", x, y)
        rows, labels = factory.return_value.fit.call_args.args
        np.testing.assert_array_equal(rows, np.zeros((8, 1)))
        np.testing.assert_array_equal(labels, [0] * 4 + [1] * 4)
        p = np.tile(np.array([0.99, 0.2, 0.8])[:, None], (1, 4))
        np.testing.assert_allclose(trees.brier(p, y), 0.04)
        np.testing.assert_array_equal(trees.thresholds(p, y), 0.8)
        p[1, 2] = np.nan
        with self.assertRaises(ValueError):
            trees.thresholds(p, y)

    def test_reject_leaking_or_unordered_folds(self):
        issues = np.array([0, 300, 600])
        x = np.zeros((3, 4, 1))
        y = np.zeros((3, 4))
        with self.assertRaises(ValueError):
            trees.oof("extra", x, y, issues[::-1])
        with (
            patch.object(
                trees.study.ml, "folds", return_value=[(issues == 0, issues > 0)]
            ),
            self.assertRaises(ValueError),
        ):
            trees.oof("extra", x, y, issues)

    def test_predict_each_pixel_and_reject_invalid_probabilities(self):
        model = Mock()
        x = np.zeros((4, 7, 4, 6))
        model.predict_proba.return_value = np.tile(np.array([0.9, 0.1]), (112, 1))
        p = trees.predict(model, x)
        self.assertEqual(p.shape, (4, 7, 4))
        np.testing.assert_array_equal(p, 0.1)
        model.predict_proba.return_value[0, 1] = np.nan
        with self.assertRaises(ValueError):
            trees.predict(model, x)
