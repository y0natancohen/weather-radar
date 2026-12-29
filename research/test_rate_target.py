import itertools
import unittest

import numpy as np

from research import rain_target as target


class RateLabelsTest(unittest.TestCase):
    def test_contract(self):
        self.assertEqual(target.RATE_TARGET, "rain_peak3_in_centered5_v1")
        self.assertEqual(target.RATE_CLASSES, ("Dry", "Light", "Moderate", "Heavy", "Violent"))
        self.assertEqual(target.RATE_THRESHOLDS, (2.5 / 60, 10 / 60, 50 / 60))
        self.assertNotEqual(target.TARGET, target.RATE_TARGET)
        with self.assertRaises(ValueError):
            target.require_target({"target_id": target.RATE_TARGET})

    def check_window(self, window, expected):
        readings = {60 * i: x for i, x in enumerate(window)}
        self.assertEqual(target.rate_observed(readings, 120, unit=60), expected)
        np.testing.assert_array_equal(target.rate_labels(window, [2]), [expected])

    def test_exact_thresholds(self):
        self.check_window([0] * 5, 0)
        self.check_window([0, 0, .001, 0, 0], 1)
        for k, rate in enumerate(target.RATE_THRESHOLDS, 2):
            self.check_window([rate] * 5, k)
            depth = 3 * rate
            self.check_window([0, depth, 0, 0, 0], k)
            self.check_window([0, np.nextafter(depth, 0), 0, 0, 0], k - 1)
        self.check_window([0, .001, .022, .102, 0], 2)
        self.check_window([0, .001, .03, .469, 0], 3)
        self.check_window([0, .01, .48, 2.01, 0], 4)

    def test_three_durations(self):
        for pos in range(3):
            window = [0] * 5
            window[pos:pos+3] = [.1, .1, .3]
            self.check_window(window, 3)
        self.check_window([.4, 0, 0, 0, .4], 2)
        self.check_window([0, .1, .3, .2, 0], 3)
        self.check_window([0, 0, .2, 0, 0], 2)

    def test_integer_tip_reference(self):
        ticks = np.array(list(itertools.product([0, 1, 2, 3, 4, 8, 9, 11, 25], repeat=5)))
        peak = np.lib.stride_tricks.sliding_window_view(ticks, 3, axis=1).sum(axis=2).max(axis=1)
        expected = np.digitize(peak, [1, 2, 5, 25])
        labels = target.rate_labels(ticks.ravel() / 10, np.arange(len(ticks)) * 5 + 2)
        np.testing.assert_array_equal(labels, expected)

    def test_complete_windows_only(self):
        for i in range(5):
            readings = {j: 1.0 for j in range(5) if j != i}
            self.assertIsNone(target.rate_observed(readings, 2))
            for invalid in (-1, np.nan, np.inf):
                mm = np.ones(5)
                mm[i] = invalid
                np.testing.assert_array_equal(target.rate_labels(mm, [2]), [-1])
                with self.assertRaises(ValueError):
                    target.rate_observed(dict(enumerate(mm)), 2)
        np.testing.assert_array_equal(target.rate_labels([], [1, 2]), [-1, -1])
        np.testing.assert_array_equal(target.rate_labels([0]*6, [-2, 2, 6, 1, 3]), [-1, 0, -1, -1, 0])
        np.testing.assert_array_equal(target.rate_labels([0]*5, []), [])

    def test_invalid_inputs(self):
        for mm, indices in (([False]*5, [2]), ([[1]*5], [2]), ([0]*5, [2.5]), ([0]*5, [[2]])):
            with self.assertRaises(ValueError):
                target.rate_labels(mm, indices)
        for bad in (False, np.bool_(True), None, "dry"):
            with self.assertRaises(ValueError):
                target.rate_observed(dict(enumerate([bad]*5)), 2)
        for unit in (0, -1, True, np.nan):
            with self.assertRaises(ValueError):
                target.rate_observed({2: 1}, 2, unit=unit)


class RankedProbabilityScoreTest(unittest.TestCase):
    def test_order_and_normalization(self):
        for observed, forecast in itertools.product(range(5), repeat=2):
            score = target.rps(observed, np.eye(5)[forecast])
            self.assertEqual(score, abs(observed - forecast) / 4)

    def test_ordinal_not_binary(self):
        self.assertEqual(target.rps([3], [[0, 0, .5, .25, .25]]), (.5**2 + .25**2) / 4)
        self.assertEqual(target.rps([0, 2], np.eye(5)[[4, 2]], [3, 1]), .75)

    def test_stacked_rows(self):
        y = np.array([[2, 3], [0, 4]])
        mass = np.arange(1, 21).reshape(2, 2, 5)
        mass = mass / mass.sum(-1, keepdims=True)
        weights = np.array([[1, 3], [2, 4]])
        errors = [np.average((mass[..., j:].sum(-1) - (y >= j))**2, weights=weights)
                  for j in range(1, 5)]
        self.assertAlmostEqual(target.rps(y, mass, weights), np.mean(errors))

    def test_invalid_score_rejected(self):
        mass = np.eye(5)[[2]]
        for y in ([-1], [5], [True], [2.1], []):
            with self.assertRaises(ValueError):
                target.rps(y, mass)
        for p in ([[0]*5], [[0, 0, 0, 0, np.nan]], [[-1, 1, 1, 0, 0]], mass[:, :4], mass[0]):
            with self.assertRaises(ValueError):
                target.rps([2], p)
        for w in ([0], [-1], [np.nan], [np.inf], [1, 1]):
            with self.assertRaises(ValueError):
                target.rps([2], mass, w)


if __name__ == "__main__":
    unittest.main()
