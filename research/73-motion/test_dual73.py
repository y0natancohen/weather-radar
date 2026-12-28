from __future__ import annotations

import unittest
from unittest.mock import patch

import dual73 as d
import learned
import numpy as np


class DualEcho(unittest.TestCase):
    def test_projected_frozen_anchors_match_old_network(self):
        rng = np.random.default_rng(73)
        x = rng.integers(256, size=(3, 13, 5, 5, 15), dtype=np.uint8)
        config = d.frozen_model()
        y = d.predict(x, config)
        ref, _ = learned.infer(x[:, [3, 6, 12]], config)
        np.testing.assert_allclose(ref, y[:, [3, 6, 12]], atol=1e-6, rtol=0)

    def test_lead_indicators(self):
        c = d.lead_codes(3)
        np.testing.assert_array_equal(c[:4], np.tile([1, 0, 0], (4, 1)))
        np.testing.assert_allclose(c[4], [2 / 3, 1 / 3, 0])
        np.testing.assert_allclose(c[9], [0, 0.5, 0.5])
        np.testing.assert_array_equal(d.lead_codes(13), np.eye(13))
        with self.assertRaisesRegex(ValueError, "indicators"):
            d.lead_codes(9)

    def test_interpolated_coverage_only_uses_anchors(self):
        p = np.full((1, 13, 1), np.nan)
        p[:, [0, 3, 6, 12], 0] = [0, 0.6, 0.9, 0.3]
        np.testing.assert_allclose(
            d.interpolate(p)[0, :, 0],
            [0, 0.2, 0.4, 0.6, 0.7, 0.8, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3],
        )

    def test_issue_time_lag_and_independent_future_targets(self):
        import fields73

        observed = []

        def read(stamp):
            observed.append(stamp)
            return stamp, np.full((328, 328), (stamp - 100) // 5, np.int16)

        def project(frames):
            self.assertEqual(observed, [85, 90, 95, 100])
            self.assertEqual([t for t, _ in frames], observed)
            return np.zeros((13, 82, 82, 15), np.uint8)

        with (
            patch.object(d.radar, "minutes", {110, 115, 170}, create=True),
            patch.object(d.radar, "read", read),
            patch.object(fields73, "features", project),
        ):
            _, targets = d.sample(100)
        np.testing.assert_array_equal(targets[:, 0], [2, 3] + [255] * 10 + [14])

    def test_feature_shape(self):
        x = np.zeros((4, 13, 3, 15), np.uint8)
        x[..., 2] = 153
        f = d.design(x, 13)
        self.assertEqual(f.shape, (4, 13, 3, 28))
        np.testing.assert_allclose(f[..., 2], 0.6)
        np.testing.assert_array_equal(f[0, :, 2, 15:], np.eye(13))
        with self.assertRaisesRegex(ValueError, "patches"):
            d.design(x[:, :12], 13)

    def test_mask_missing(self):
        y = np.array([[[0, 0], [255, 255]], [[1, 0], [1, 0]]])
        p = np.ones_like(y, float)
        scores = d.score_pixels(y, {"x": p})
        np.testing.assert_allclose(scores["x"], [0.75, 0.5])
        y[:, 1] = 255
        with self.assertRaisesRegex(ValueError, "verifying"):
            d.score_pixels(y, {"x": p})

    def test_coverage(self):
        p = np.zeros((2, 13, 25, 25), float)
        p[1, :, 12, 12] = 1
        w = np.full((13, 25, 25), 1 / 625)
        c = d.coverage(p, w)
        np.testing.assert_array_equal(c[0], 0)
        np.testing.assert_array_equal(c[1, :, 0], 1)
        np.testing.assert_allclose(c[1, :, 1], 1 / 625)
        p[1, 1, 1, 1] = np.nan
        with self.assertRaisesRegex(ValueError, "neighborhood"):
            d.coverage(p, w)
