"""Guard the Phase 59 comparison and the exact weighted decision refit."""

import unittest

import now_replay as replay
import numpy as np


class NowReplayTest(unittest.TestCase):
    def test_complete_cohorts_and_weighted_threshold(self):
        report = replay.check_decision()
        self.assertEqual(report["pooled"]["issues"], 3460)
        self.assertEqual(report["pooled"]["weight"], 6273)
        for name in ("historical", "recent", "pooled"):
            self.assertLess(report[name]["smoothed"], report[name]["phase59"])
        self.assertEqual(report["release_threshold"], 0.11306379352728507)

    def test_invalid_forecasts_and_losing_models_cannot_supply_threshold(self):
        issue = np.arange(4)
        ref = (
            issue,
            np.array([[0.2], [0.8], [0.3], [0.7]]),
            np.array([False, True, False, True]),
            np.ones(4, dtype=int),
            2,
        )
        rows = np.column_stack((issue, [0.1, 0.9, 0.1, 0.9]))
        self.assertEqual(replay.score_rows(rows, ref)["release_threshold"], 0.9)
        for bad in (
            rows[:-1],
            rows[::-1],
            np.column_stack((issue, [0.0, 0.9, np.nan, 0.9])),
            np.column_stack((issue, ref[1])),
        ):
            with self.assertRaises(ValueError):
                replay.score_rows(bad, ref)

    def test_late_or_corrupt_tiles_fail_recent_replay(self):
        data = {
            "radar": {str(i * 60): [[1800, "bad"]] for i in (5, 10, 15, 20)},
            "images": {"bad": "YWJj"},
        }
        with self.assertRaisesRegex(ValueError, "checksum"):
            list(replay.paths_for_recent(data, [30]))
        data["radar"]["1200"][0][0] += 1
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            list(replay.paths_for_recent(data, [30]))
