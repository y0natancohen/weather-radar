import unittest
from importlib import import_module
from unittest.mock import patch

import numpy as np

study = import_module("research.71-availability.history")


class HistoryTests(unittest.TestCase):
    def test_retry_cutoff_and_corrected_revisions(self):
        t = 6000
        ledger = {str(t - 60 * k): [(t, str(k))] for k in range(10, 35, 5)}
        ledger[str(t - 600)] = [
            (t + 120, "late"),
            (t + 120, "fixed"),
            (t + 121, "future"),
        ]
        self.assertEqual(
            study.plan(ledger, [t]),
            {
                ("advanced", t): (1, ("30", "25", "20", "15")),
                ("later", t): (0, ("25", "20", "15", "fixed")),
            },
        )
        ledger[str(t - 600)] = [(t + 121, "future")]
        self.assertIsNone(study.late_exact(ledger, t))
        ledger[str(t - 600)].append((t, "timely"))
        self.assertEqual(
            study.plan(ledger, [t]), {("strict", t): (0, ("25", "20", "15", "timely"))}
        )

    def test_shifted_grid_projects_every_path_and_restores_defaults(self):
        frames = []
        for k in range(4):
            mask = np.zeros((328, 328), np.uint8)
            mask[150:163, 142 + k : 159 + k] = 1
            frames.append((mask, mask * 8))
        tr = study.radar.regional.learned.tr
        live = study.grid.live
        with (
            patch.object(tr, "trajectory", wraps=tr.trajectory) as trajectory,
            patch.object(live, "features", wraps=live.features) as growth,
        ):
            p, _ = study.point(frames, 3, 6000)
            self.assertIs(tr.trajectory, trajectory)
            self.assertIs(live.features, growth)
            self.assertEqual(growth.call_args.args[1], (5, 8, 11, 17))
            self.assertCountEqual(
                [tuple(c.args[1]) for c in trajectory.call_args_list],
                [(8, 11, 17)] * 4 + [(6, 7, 9, 10, 12, 13, 14, 15, 16)] * 2,
            )
        self.assertEqual(len(p), 4)
        self.assertTrue(all(0 <= v <= 1 for v in p))
        with self.assertRaises(ValueError):
            study.point(frames, 4, 6000)

    def test_station_uses_private_middle_and_neural_hour(self):
        actual = study.matched(([0.1, 0.2, 0.3, 0.4], 0.8), [0.7, 0.6, 0.5])
        self.assertEqual(
            actual,
            [
                0.1,
                0.7,
                study.predictor.wet30(0.6, 0.8),
                study.predictor.wet60(0.5, 0.4),
            ],
        )

    def test_missing_now_is_excluded_from_transitions_only(self):
        result = study.metrics(
            np.array([0.5, 0.6, 0.2]),
            np.array([True, False, True]),
            np.array([-1, 1, 0]),
            0.5,
        )
        self.assertEqual((result["tp"], result["fp"], result["fn"]), (1, 1, 1))
        self.assertEqual(result["slices"]["onset"]["n"], 1)
        self.assertEqual(result["slices"]["clearance"]["n"], 1)
        self.assertNotIn("continuation", result["slices"])

    def test_prior_is_scored_at_original_target_and_cutoff(self):
        scores = {("strict", 3000): ([0.1, 0.2, 0.3, 0.4], 0.8)}
        p, threshold = study.predictions(
            "prior", "grid", 15, [3900], {3900: 3000}, scores, {}
        )
        np.testing.assert_array_equal(p, [0.3])
        self.assertEqual(threshold, study.predictor.POLICY["grid"]["thresholds"]["30"])
        with self.assertRaisesRegex(ValueError, "targets differ"):
            study.predictions("prior", "grid", 15, [3600], {3600: 3000}, scores, {})
