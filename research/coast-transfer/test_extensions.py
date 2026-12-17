"""Control tests for the local radar and station experiments."""

from __future__ import annotations

import unittest

import coast_spatial
import numpy as np

import extensions


class TestExtensions(unittest.TestCase):
    def test_moving_forecast_matches_single_issue_reader(self):
        rng = np.random.default_rng(7)
        patches = rng.random((3, 4, 3, 25, 25), dtype=np.float32)
        local = rng.random((3, 2, 25, 25), dtype=np.float32)
        velocity = rng.uniform(-5, 5, (3, 4, 2)).astype(np.float32)
        velocity[0] = 0
        base = np.array([[0.2, 0.3, 0.4], [0.5, 0.7, 1], [1, 0, 0.1]])
        now, avg, *fields = extensions.radar_variants(patches, local, velocity)
        expected = [
            coast_spatial.predict(p, patch, v)
            for p, patch, v in zip(base, patches, velocity, strict=True)
        ]
        models = extensions.variants(base, 0.25, *fields, np.zeros(3))
        np.testing.assert_allclose(models["05_motion"], expected, atol=1e-12, rtol=0)
        np.testing.assert_allclose(
            models["05_motion"][0], models["hybrid"][0], atol=1e-12, rtol=0
        )
        np.testing.assert_array_equal(
            models["02_local15"][:, 1:], models["hybrid"][:, 1:]
        )
        np.testing.assert_array_equal(
            models["03_local_later"][:, 0], models["hybrid"][:, 0]
        )
        np.testing.assert_array_equal(models["07_station"], models["hybrid"])
        self.assertTrue(np.any(now != avg))

    def test_kernel_orientation_and_normalization(self):
        velocities = np.array([[[5, 0], [0, 5], [0, 0]]])
        kernels = coast_spatial.motion_kernel(velocities)[0]
        np.testing.assert_allclose(kernels.sum(axis=(1, 2)), 1)
        np.testing.assert_allclose(coast_spatial.motion_kernel(-velocities)[0], kernels)
        self.assertGreater(kernels[0, 12, 16], kernels[0, 16, 12])
        self.assertLess(kernels[1, 12, 16], kernels[1, 16, 12])
        self.assertEqual(kernels[2, 12, 16], kernels[2, 16, 12])

    def test_local_rank_influences_only_new_echo_controls(self):
        patches = np.zeros((1, 4, 3, 25, 25), dtype=np.float32)
        local = np.zeros((1, 2, 25, 25))
        velocity = np.zeros((1, 4, 2))
        original = extensions.radar_variants(patches, local, velocity)
        local[0, 0, 12, 12] = 4
        changed = extensions.radar_variants(patches, local, velocity)
        self.assertGreater(changed[0][0], changed[1][0])
        self.assertGreater(changed[1][0], original[1][0])
        self.assertEqual(changed[-1][0], 2)
        np.testing.assert_array_equal(original[2], changed[2])
        np.testing.assert_array_equal(original[4], changed[4])

    def test_kfar_age_missing_and_zero_are_different(self):
        coast = [0.0] * 60
        weight = extensions.station_weight
        self.assertEqual(weight(coast, []), 0.375)
        self.assertEqual(weight(coast, [(40, 1)]), 0.375)
        self.assertEqual(weight(coast, [(30, 0)]), 0.25)
        self.assertEqual(weight(coast, [(35, 1), (30, 0)]), 0.125)
        self.assertEqual(weight([*coast[1:], 1], []), 0.125)
        for observations in [[(25, 1)], [(30, float("nan"))], [(30, -1)]]:
            with self.assertRaises(ValueError):
                weight(coast, observations)
        with self.assertRaises(ValueError):
            weight(coast[:-1], [])

    def test_chronological_purge(self):
        t = np.array(
            [
                extensions.minute(day)
                for day in (
                    "2024-10-01",
                    "2025-01-24",
                    "2025-02-19",
                    "2025-08-12",
                    "2025-11-23",
                    "2026-02-01",
                )
            ]
        )
        folds = list(extensions.folds(t))
        self.assertEqual(len(folds), 5)
        for train, validate in folds:
            self.assertGreaterEqual(min(t[validate]) - max(t[train]), 3 * 1440)
        t[0] = t[1] - 2 * 1440
        with self.assertRaises(ValueError):
            list(extensions.folds(t))

    def test_stack_materializes_only_earlier_rows_for_fitting(self):
        from unittest.mock import patch

        times = np.array(
            [
                extensions.minute(day)
                for day in (
                    "2024-10-01",
                    "2025-01-24",
                    "2025-02-19",
                    "2025-08-12",
                    "2025-11-23",
                    "2026-02-01",
                    "2026-12-03",
                )
            ]
        )
        designs = [np.column_stack([np.ones(7), np.arange(7)])]
        wet = np.arange(6) % 2
        train = np.arange(7) < 6
        with patch.object(
            extensions, "ridge_predictions", wraps=extensions.ridge_predictions
        ) as fitting:
            p, details = extensions.stack(designs, times, wet, train, ~train)
        self.assertEqual(p.shape, (1,))
        self.assertEqual(details["rows"], 5)
        self.assertEqual(fitting.call_count, 6)
        for n, call in enumerate(fitting.call_args_list, start=1):
            _, mask, labels, validate = call.args
            np.testing.assert_array_equal(labels, wet[:n])
            self.assertGreater(min(times[validate]), max(times[mask]) + 62)
