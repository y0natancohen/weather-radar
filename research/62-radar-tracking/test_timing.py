import json
import unittest

import numpy as np
from timing import evaluate, transitions


class TimingTests(unittest.TestCase):
    def test_first_sustained_change_spikes_and_unconfirmed_tail(self):
        paths = np.array(
            [
                [1, 1, 0, 1, 0, 0],
                [1, 0, 1, 1, 0, 0],
                [0, 0, 1, 0, 0, 1],
                [0, 0, 0, 0, 1, 1],
            ],
            bool,
        )
        times, counts = transitions(paths)
        np.testing.assert_array_equal(times, [5, 15, 0, 25])
        self.assertEqual(counts["false_starts"], 2)
        self.assertEqual(counts["paths_with_false_starts"], 2)
        self.assertEqual(counts["pending_at_cutoff"], 1)
        self.assertEqual(counts["right_censored"], 1)
        self.assertEqual(counts["confirmed"], 3)

    def test_arrivals_clearances_and_unmatched(self):
        obs = np.zeros((1, 15, 9), np.int8)
        obs[0, 2:, 0:2] = 1
        obs[0, :4, 3] = 1
        obs[0, 5:, 4] = 1
        forecasts = np.zeros((1, 2, 14, 9), bool)
        forecasts[0, 0, 0:, 0] = True
        forecasts[0, 0, 2:, 2] = True
        forecasts[0, 0, :4, 3] = True
        out = evaluate(obs, forecasts, ["moving", "quiet"])
        arrival = out["25"]["arrival"]
        self.assertEqual(arrival["paths"], 8)
        self.assertEqual(arrival["observed"]["pending_at_cutoff"], 1)
        self.assertEqual(arrival["observed"]["confirmed"], 2)
        self.assertEqual(out["40"]["arrival"]["observed"]["confirmed"], 3)
        moving = arrival["methods"]["moving"]
        self.assertEqual(moving["matched"], 1)
        self.assertEqual(moving["false"], 1)
        self.assertEqual(moving["missed"], 1)
        self.assertEqual(moving["neither"], 5)
        self.assertEqual(moving["bias_min"], -5)
        self.assertEqual(moving["mae_min"], 5)
        self.assertEqual(moving["within_5_fraction_union"], 1 / 3)
        self.assertIsNone(arrival["methods"]["quiet"]["mae_min"])
        self.assertEqual(out["25"]["clearance"]["methods"]["moving"]["missed"], 1)
        self.assertEqual(out["40"]["clearance"]["methods"]["moving"]["bias_min"], 5)
        json.dumps(out, allow_nan=False)

    def test_gap_excludes_only_affected_cutoffs(self):
        obs = np.zeros((2, 15, 9), np.int8)
        obs[0, 6] = -1
        obs[1, 3] = -1
        obs[:, 9:] = 1
        out = evaluate(obs, np.zeros((2, 1, 14, 9), bool), ["still"])
        self.assertEqual(out["25"]["complete_origins"], 1)
        self.assertEqual(out["40"]["missing_origins"], 2)
        self.assertEqual(out["70"]["arrival"]["paths"], 0)
        self.assertEqual(out["70"]["arrival"]["methods"]["still"]["missed"], 0)
        self.assertIsNone(
            out["70"]["clearance"]["methods"]["still"]["within_5_fraction_union"]
        )

    def test_shared_matches_hold_hit_set_constant(self):
        obs = np.zeros((1, 15, 9), np.int8)
        obs[0, 2:, :2] = 1
        forecasts = np.zeros((1, 2, 14, 9), bool)
        forecasts[0, 0, 0:, 0] = True
        forecasts[0, 0, 2:, 1] = True
        forecasts[0, 1, 1:, 1] = True
        state = evaluate(obs, forecasts, ["combined", "spread"])["25"]
        self.assertEqual(state["arrival"]["common_matches"], 1)
        self.assertEqual(
            state["arrival"]["common_mae_min"], {"spread": 0, "combined": 5}
        )
        self.assertIsNone(state["clearance"]["common_mae_min"]["combined"])

    def test_invalid_initial_scan(self):
        obs = np.zeros((1, 15, 9), np.int8)
        obs[0, 0, 0] = -1
        with self.assertRaises(ValueError):
            evaluate(obs, np.zeros((1, 1, 14, 9), bool), ["still"])
