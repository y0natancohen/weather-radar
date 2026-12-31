import unittest

import numpy as np
from review84 import (
    CURRENT,
    FUTURE,
    OTHER,
    decisions,
    distinct,
    fits,
    grouped_f1,
    masses,
    scenarios,
    timeline,
)


class ComparisonTest(unittest.TestCase):
    def test_both_factors_change_independently_and_equality_is_wet(self):
        smaller = CURRENT * 0.75
        old = smaller[None, :]
        new = CURRENT[None, :]
        cases = scenarios(old, new, smaller)
        for case in ("current", "motion", "lower", "both"):
            p, cut = cases[case]
            self.assertIs(p, new if case in ("motion", "both") else old)
            self.assertIs(cut, smaller if case in ("lower", "both") else CURRENT)
            self.assertEqual((p >= cut).sum(), 0 if case == "current" else 3)

    def test_overlapping_targets_count_once_even_if_different_leads_signal(self):
        t = np.array([0, 900, 1800])
        calls = np.array([[False, True, True], [True, False, False], [False, True, False]])
        wet = np.array([[False, False, True], [False, False, False], [False, True, False]])
        self.assertEqual(distinct(t, calls, wet), {"wet": 1, "hits": 1, "dry": 5, "false_alarms": 1})
        wet[0, 1] = True
        with self.assertRaises(ValueError):
            distinct(t, calls, wet)

    def test_probability_mass_at_a_motion_only_intermediate_forecast(self):
        wet = timeline(np.array([[0.0, 0.0, 0.6, 0.3]]), np.full((1, len(OTHER)), 0.4))
        shares = np.eye(4)[None, :, :]
        bars = masses(wet, shares)
        np.testing.assert_allclose(bars.sum(axis=2), 1.0)
        np.testing.assert_allclose(bars[0, 1], [0.8, 2 / 15, 1 / 15, 0, 0])
        np.testing.assert_allclose(wet[:, FUTURE], [[0.0, 0.6, 0.3]])
        np.testing.assert_allclose(bars[0, 9, 1:], [0, 0, 0.425 * 2 / 3, 0.425 / 3])

    def test_cutoffs_reject_partial_targets_and_do_not_split_ties(self):
        wet = np.array([[0.6], [0.6], [0.1]])
        np.testing.assert_array_equal(fits(wet, np.array([[1], [0], [0]])), [0.6])
        with self.assertRaises(ValueError):
            fits(wet, np.array([[1], [-1], [0]]))

    def test_prior_gap_excludes_only_transition_metrics(self):
        stats = decisions(
            np.array([False, True, True]),
            np.array([3, 1, 0]),
            np.array([-1, 0, 1]),
            np.array([True, False, False]),
        )
        self.assertEqual((stats["heavy_missed"], stats["burst_missed"], stats["fn"]), (1, 1, 1))
        self.assertEqual((stats["onset"]["tp"], stats["onset"]["fn"]), (1, 0))
        self.assertEqual((stats["cessation"]["fn"], stats["prior_missing"]), (1, 1))

    def test_resampling_keeps_whole_groups_together(self):
        events = np.ones((3, 3), dtype=bool)
        calls = events.copy()
        calls[1] = False
        f1 = grouped_f1(calls, events, np.array([1, 1, 2]))
        np.testing.assert_allclose(np.unique(f1), [2 / 3, 0.8, 1])
