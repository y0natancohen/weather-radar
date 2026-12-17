import unittest

import numpy as np
from consensus import fit, gram_matrix


class ConsensusTest(unittest.TestCase):
    def test_fit_concentrates_on_correct_trajectory(self):
        truth = np.zeros((82, 82), np.float32)
        truth[20:50] = 1
        gram = gram_matrix([1 - truth, 0.5 * truth, truth], truth)
        weights = fit(gram)
        self.assertAlmostEqual(weights.sum(), 1)
        self.assertGreater(weights[-1], 0.9999)
        self.assertTrue(np.all(weights >= 0))

    def test_no_evidence_leaves_equal_weights(self):
        np.testing.assert_allclose(fit(np.zeros((5, 5))), [0.25] * 4)
