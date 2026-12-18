import unittest

import numpy as np
from transitions import context, mix, transition_models


class TransitionTests(unittest.TestCase):
    def test_mixture_weights(self):
        np.testing.assert_allclose(
            mix(np.array([0, 0.25, 1]), 0.2, 0.8), [0.2, 0.35, 0.8]
        )

    def test_no_labels_at_prediction(self):
        rng = np.random.default_rng(85)
        x = rng.normal(size=(27, 3))
        labels = np.tile([[0, 0], [0, 2], [1, 0], [3, 4]], (6, 1))
        train = np.arange(len(labels)) < 20
        labels[19, 0] = -1
        labels[18, 1] = -1
        w = np.arange(1, len(labels) + 1)
        predictions = transition_models(x, labels, w, train, 0)
        labels[~train] = -1
        train[18:20] = False
        reference = transition_models(x, labels, w, train, 0)
        for name, p in predictions.items():
            self.assertEqual(p.shape, (27,))
            self.assertTrue(((p >= 0) & (p <= 1)).all())
            np.testing.assert_array_equal(p, reference[name])

    def test_incomplete_training_transitions(self):
        y = np.array([[0, 0], [0, 1], [4, 0]])
        with self.assertRaisesRegex(ValueError, "four transitions"):
            transition_models(np.eye(3), y, np.ones(3), np.ones(3, bool), 0)

    def test_reject_misaligned_scans(self):
        with self.assertRaisesRegex(ValueError, "aligned"):
            context(
                np.empty((2, 23)),
                np.empty((2, 3, 3, 4)),
                np.empty((1, 3, 25, 25, 15), np.uint8),
            )
