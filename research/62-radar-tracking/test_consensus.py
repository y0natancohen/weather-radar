import unittest
from unittest.mock import Mock, call, patch

import consensus
import cv2
import numpy as np
from consensus import fit, gram_matrix
from fields import score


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

    def test_rare_echo_fit_recovers_observed_frequency(self):
        truth = np.zeros((82, 82))
        truth[10, 10] = 1
        wet = np.zeros_like(truth)
        wet[10, 10:15] = 1
        gram = gram_matrix([wet, np.zeros_like(truth)], truth)
        np.testing.assert_allclose(fit(gram), [0.2, 0.8], atol=1e-6)

    def test_fit_enforces_nonnegative_weights_during_optimization(self):
        # Projecting onto the simplex shifts the two active coordinates equally.
        design = np.column_stack((np.eye(3), [0.4, 0.8, -0.2]))
        np.testing.assert_allclose(fit(design.T @ design), [0.3, 0.7, 0], atol=1e-6)

    def test_solver_failure_and_bound_roundoff(self):
        with patch.object(consensus, "minimize") as solve:
            solve.return_value = Mock(success=False, message="iteration limit")
            with self.assertRaisesRegex(RuntimeError, "iteration limit"):
                fit(np.eye(4))
            np.testing.assert_allclose(solve.call_args.args[1], [1 / 3] * 3)
            self.assertEqual(solve.call_args.kwargs["bounds"], [(0, 1)] * 3)
            solve.return_value = Mock(
                success=True, x=np.array([-1e-7, 1.0000001, 1e-7])
            )
            np.testing.assert_array_equal(
                fit(np.eye(4)), np.array([0, 1, 1e-7]) / 1.0000001
            )

    def test_sample_reads_target_scans_and_clips_blend_roundoff(self):
        self.addCleanup(cv2.setNumThreads, cv2.getNumThreads())
        wet = np.ones((3, 82, 82), dtype=np.float32)
        dry = np.zeros_like(wet)
        forecasts = [(wet, wet * 16, None), (dry, dry, None)] * 2
        weights = np.array(
            [[1 + 1e-12, -1e-12, 0, 0], [0, 1, 0, 0], [-1e-12, 1 + 1e-12, 0, 0]]
        )
        truth = np.ones((328, 328), dtype=np.float32)
        with (
            patch.object(consensus, "quartet") as quartet,
            patch.object(consensus, "predict", return_value=forecasts) as predict,
            patch.object(consensus, "index", return_value={1025, 1070}),
            patch.object(consensus, "read", return_value=(None, truth)) as read,
        ):
            earliest, missing, latest = consensus.sample((1000, weights))
        quartet.assert_called_once_with(1000)
        predict.assert_called_once_with(
            quartet.return_value, consensus.ARMS, consensus.STEPS
        )
        self.assertEqual(read.call_args_list, [call(1025), call(1070)])
        self.assertIsNone(missing)
        np.testing.assert_array_equal(earliest[-1], earliest[0])
        np.testing.assert_array_equal(latest[-1], latest[1])

    def test_training_and_evaluation_reject_unpaired_worker_results(self):
        groups = {"202501010000": "a", "202501010030": "b"}
        pool = Mock()
        for counts in ((3,), (3, 2)):
            pool.map.return_value = [[np.eye(5)] * n for n in counts]
            with self.subTest(train=counts), self.assertRaisesRegex(ValueError, "zip"):
                consensus.train(pool, {"development": groups})

        model = {"cuts": {"20260101": {"weights": np.eye(4)[:3]}}}
        wet = np.ones((82, 82), dtype=np.float32)
        row = [score(wet, wet, wet)] * 5
        for counts in ((3,), (3, 4), (2, 2)):
            pool.map.return_value = [[row] * n for n in counts]
            with (
                self.subTest(evaluate=counts),
                self.assertRaisesRegex(ValueError, "zip"),
            ):
                consensus.evaluate(pool, {"selection": groups}, "selection", model)
