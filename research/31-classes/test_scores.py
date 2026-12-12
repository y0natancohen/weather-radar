import unittest
import numpy as np
from evaluate_classes import ranked_errors


class OrderedProbabilities(unittest.TestCase):
    def test_perfect_neighbor_and_opposite(self):
        p = np.repeat(np.eye(5)[[0]], 3, axis=0)
        scores = ranked_errors(p, np.array([0, 1, 4])).mean(axis=1)
        np.testing.assert_allclose(scores, [0, 0.25, 1])

    def test_invalid_rows(self):
        for row in ([0.15]*5, [-0.1, 1.1, 0, 0, 0], [float("nan")]*5):
            with self.assertRaises(ValueError):
                ranked_errors(np.array([row]), np.array([0]))
