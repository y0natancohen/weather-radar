from __future__ import annotations

import unittest
from unittest.mock import patch

import fields73 as f
import numpy as np


class IntermediateFields(unittest.TestCase):
    def test_full_patch_matches_original_feature_extractor(self):
        y, x = np.indices((328, 328))
        frames = []
        for step in range(4):
            r = (x - 160 - step * 2) ** 2 + (y - 170 + step) ** 2
            rank = np.clip(12 - r // 18, 0, 12).astype(np.float32)
            frames.append(((rank > 0).astype(np.uint8), rank))
        velocity = f.tr.flows(frames, ["lk", "rank"])
        dense = f.features(frames, velocity)
        self.assertEqual(dense.shape, (13, 82, 82, 15))
        self.assertEqual(dense.dtype, np.uint8)
        with patch.object(f.tr, "flows", return_value=velocity):
            frozen = f.learned.features(frames)
        np.testing.assert_array_equal(dense[[3, 6, 12]], frozen)
        np.testing.assert_array_equal(
            dense[[0, 1, 10]], f.features(frames, velocity, (2, 3, 12))
        )
        self.assertTrue(np.any(dense[1] != dense[0]))

    def test_blank_four_scans(self):
        blank = np.zeros((328, 328), np.uint8)
        self.assertFalse(f.features([(blank, blank)] * 4).any())

    def test_intermediate_forecasts_ignore_all_nonanchors(self):
        data = np.full((13, 82, 82), np.nan, np.float32)
        for j in f.ANCHORS:
            data[j] = j / 12
        (coverage, rank), clipped = f.interpolate((data, data * 12))
        self.assertFalse(clipped.any())
        expected = np.broadcast_to(np.arange(13)[:, None, None], data.shape)
        np.testing.assert_allclose(coverage, expected / 12, atol=1e-7)
        np.testing.assert_allclose(rank, expected, atol=1e-6)
        (moving, _), shifted = f.interpolate(
            (data, data * 12), np.zeros((2, 328, 328), np.float32)
        )
        np.testing.assert_array_equal(moving, coverage)
        self.assertFalse(shifted.any())

    def test_forward_and_reverse_alignment(self):
        data = np.full((13, 82, 82), np.nan, np.float32)
        for j in f.ANCHORS:
            data[j].fill(0)
            data[j, 44 - j, 23 + 2 * j] = 1
        flow = np.empty((2, 328, 328), np.float32)
        flow[0], flow[1] = 2, -1
        (moved, rank), clipped = f.interpolate((data, data * 12), flow)
        np.testing.assert_array_equal(moved[list(f.ANCHORS)], data[list(f.ANCHORS)])
        for j in range(13):
            self.assertEqual(moved[j, 44 - j, 23 + 2 * j], 1)
            self.assertEqual(np.count_nonzero(moved[j]), 1)
            self.assertAlmostEqual(rank[j, 44 - j, 23 + 2 * j], 12, places=5)
        self.assertFalse(clipped[f.PATCH].any())
        self.assertTrue(clipped[1, 0, 0])
        self.assertTrue(clipped[11, -1, -1])
        self.assertFalse(clipped[list(f.ANCHORS)].any())

    def test_both_endpoint_weights(self):
        fields = np.zeros((13, 82, 82), np.float32)
        fields[6, 40, 35] = 1
        fields[12, 40, 43] = 1
        velocity = np.zeros((2, 328, 328), np.float32)
        velocity[0] = 1
        (wet, _), _ = f.interpolate((fields, fields), velocity)
        self.assertAlmostEqual(wet[7, 40, 36], 5 / 6)
        self.assertAlmostEqual(wet[7, 40, 38], 1 / 6)
        self.assertAlmostEqual(wet[9, 40, 38], 0.5)
        self.assertAlmostEqual(wet[9, 40, 40], 0.5)

    def test_no_implicit_grid_resize(self):
        fields = np.zeros((13, 25, 25), np.float32)
        with self.assertRaisesRegex(ValueError, "combined"):
            f.interpolate((fields, fields))


if __name__ == "__main__":
    unittest.main()
