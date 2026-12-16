import unittest
import numpy as np
import replay


class ReplayTests(unittest.TestCase):
    def test_no_scans_or_targets_cross_a_boundary(self):
        for h in replay.HORIZONS:
            for month, split in [(1, 0), (7, 1)]:
                issues = replay.midnight(month) + np.array([-h-3, -h-2, 24, 25])
                masks = replay.splits(issues, h)
                np.testing.assert_array_equal(masks[split], [True, False, False, False])
                np.testing.assert_array_equal(masks[split+1], [False, False, False, True])

    def test_one_score_alone_cannot_select_a_challenger(self):
        scores = {"served": np.array([.1,.1]), "coverage": np.array([.15,.05])}
        self.assertEqual(replay.choose(scores), "served")
        scores["echo"] = np.array([.09,.09])
        self.assertEqual(replay.choose(scores), "echo")

    def test_rain_and_intensity_errors_are_distinct(self):
        truth = np.eye(5)[[4, 0]]
        forecasts = np.eye(5)[[1, 4]]
        np.testing.assert_allclose(replay.errors(forecasts, truth), [[0,.75], [1,1]])

    def test_paired_day_intervals_preserve_constant_effect(self):
        delta = np.array([[.2,-.1]]*3)
        bounds = replay.intervals(delta, np.array([1,1,30]), [1,1,2])
        np.testing.assert_allclose(bounds, [[.2,.2],[-.1,-.1]])

    def test_storm_gaps_and_wet_neighbors(self):
        mm = np.zeros(800)
        mm[[1, 6, 11, 380]] = .1
        mm[9] = np.nan
        np.testing.assert_array_equal(replay.storm_ids(mm, np.array([3,6,13,378])), [1,1,2,3])

    def test_refit_checks_every_class_probability(self):
        x = np.eye(2)
        frozen = np.zeros((2,5))
        fit = frozen.copy()
        fit[1,3] = .0001
        replay.check_refit(x, fit, frozen)
        fit[1,3] = .01
        with self.assertRaises(AssertionError):
            replay.check_refit(x, fit, frozen)

    def test_check_rejects_score_and_decision_drift(self):
        replay.check_result({"score": [.1+1e-9]}, {"score": [.1]})
        with self.assertRaises(AssertionError):
            replay.check_result({"score": [.11]}, {"score": [.1]})
        with self.assertRaises(ValueError):
            replay.check_result({"choice":"echo"}, {"choice":"served"})

    def test_frozen_panel_covers_the_same_issue_time_features(self):
        issue, fields, weights, mm, start = replay.data()
        growth, rank, persistence, *_ = replay.sample()
        np.testing.assert_array_equal(fields[:, 0], np.column_stack([growth, rank, persistence]))
        self.assertEqual(len(issue), len(weights))
        self.assertTrue((weights > 0).all())

    def test_target_definition_preserves_missing_windows(self):
        mm = np.array([0., .1, 0., 0., 0., .3, np.nan])
        target = np.array([2,3,4])
        np.testing.assert_array_equal(replay.labels(mm, target), [1,3,-1])
