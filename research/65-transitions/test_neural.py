import tempfile
import unittest
from pathlib import Path

import neural
import numpy as np


class NeuralTransitionTest(unittest.TestCase):
    def test_onset_and_continuation_are_the_future_wet_classes(self):
        labels = np.array([[0, 0, 1, 4], [2, 0, 2, 0]])
        joint = neural.outcomes(labels, joint=True)
        binary = neural.outcomes(labels, joint=False)
        np.testing.assert_array_equal(joint.argmax(axis=1), [0, 1, 1, 2, 3, 2])
        np.testing.assert_array_equal(joint[:, 1::2].sum(axis=1), binary[:, 1])
        with self.assertRaises(ValueError):
            neural.outcomes(np.array([[0, 1, -1, 0]]), joint=False)

    def test_complete_issues_only_and_radar_warmup(self):
        panel = {
            "issue": neural.CUTOFF + np.arange(-1, 4),
            "train": np.ones((5, 3), bool),
            "validation": np.zeros((5, 3), bool),
            "test": np.zeros((5, 3), bool),
            "labels": np.zeros((5, 4), int),
        }
        panel["train"][2, 2] = False
        panel["labels"][3, 0] = -1
        panel["labels"][4, 2] = -1
        np.testing.assert_array_equal(
            neural.training(panel, "nn_joint"), [True, True, False, False, False]
        )
        np.testing.assert_array_equal(
            neural.training(panel, "nn_dual"), [False, True, False, False, False]
        )
        panel["test"][1, 2] = True
        with self.assertRaisesRegex(ValueError, "overlapping"):
            neural.training(panel, "nn_dual")

    def test_joint_gradient_with_sampling_weights(self):
        rng = np.random.default_rng(71)
        x = np.column_stack([np.ones(8), rng.normal(size=(8, 3))])
        y = np.eye(4)[np.arange(8) % 4]
        w = np.array([1, 30, 1, 1, 1, 1, 1, 1])
        params = rng.normal(
            size=(x.shape[1] * neural.WIDTH + (x.shape[1] + neural.WIDTH) * 4)
        )
        _, gradient = neural.objective(params, x, y, w)

        def loss(a):
            return neural.objective(a, x, y, w)[0]

        step = 1e-5
        empirical = [
            (loss(params + v) - loss(params - v)) / (2 * step)
            for v in step * np.eye(len(params))
        ]
        np.testing.assert_allclose(gradient, empirical, atol=1e-7, rtol=0)

    def test_control_arms_exclude_dual_flow_at_every_horizon(self):
        x = np.arange(23)[None, :]
        tracks = np.arange(36).reshape(1, 3, 3, 4)
        base = neural.features(x, tracks, "nn_joint")
        np.testing.assert_array_equal(base, neural.features(x, tracks, "nn_binary"))
        tracks[:, :, 2] += 300
        np.testing.assert_array_equal(base, neural.features(x, tracks, "nn_joint"))
        dual = neural.features(x, tracks, "nn_dual")
        np.testing.assert_array_equal(
            dual[..., -2:], [[[308, 310], [320, 322], [332, 334]]]
        )
        np.testing.assert_array_equal(
            dual[..., 8:11], np.arange(3, 12).reshape(1, 3, 3)
        )
        np.testing.assert_array_equal(
            dual[..., 11:14], np.arange(14, 23).reshape(1, 3, 3)
        )

    def test_context_rejects_out_of_order_scans_and_catches_off_center_echo(self):
        issue = np.array([300, 305])
        patch = np.zeros((2, 3, 25, 25, 15), np.uint8)
        patch[1, 2, 0, 3, 1] = 255
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "archive.npz"
            np.savez(path, issue=issue, features=patch)
            with self.assertRaises(AssertionError):
                neural.context(path, issue[::-1])
            result = neural.context(path, issue)
        np.testing.assert_array_equal(result[0], 0)
        np.testing.assert_array_equal(result[1, 2, :-2], 0)
        self.assertEqual(result[1, 2, -2], 1)
        self.assertGreater(result[1, 2, -1], 0)

    def test_unseen_features_and_labels_never_influence_the_fit(self):
        rng = np.random.default_rng(73)
        x = rng.normal(size=(42, 3, 4))
        labels = rng.integers(0, 2, size=(42, 4))
        w = np.ones(42)
        rows = np.arange(40)
        p = neural.infer(x, *neural.fit(x, rows, labels, w, joint=True))
        x[40:] = 1000
        labels[40:] = -1
        w[40:] = np.nan
        q = neural.infer(x, *neural.fit(x, rows, labels, w, joint=True))
        np.testing.assert_array_equal(p[:40], q[:40])
        self.assertTrue(((q >= 0) & (q <= 1)).all())
        self.assertEqual(q.shape, (42, 3))
