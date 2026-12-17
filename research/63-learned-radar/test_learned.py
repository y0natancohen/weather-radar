import unittest
from unittest.mock import patch

import area
import learned
import measure
import numpy as np
import receipts


class TestRadar(unittest.TestCase):
    def test_grid_matches_full_benchmark_in_both_zones_and_skips_gaps(self):
        rng = np.random.default_rng(71)
        p = rng.random((3, 3, 82, 82)).astype(np.float32)
        y = rng.integers(0, 3, p.shape, dtype=np.uint8)
        y[0, 1] = 255
        y[:, 2] = 255
        p[0, 0, :8] = 1
        p[1, 0, -8:] = 0
        p[:, 1, 35:41, 35:41] = 0.3
        result = measure.sweep(p, y)
        for i, cut in enumerate(measure.CUTS):
            for j in range(2):
                sums = sum(
                    measure.fields.score((a >= cut).astype(np.float32), a, b)
                    for a, b in zip(p[:, j], y[:, j])
                    if b[0, 0] != 255
                )
                np.testing.assert_array_equal(
                    result[i, j], measure.benchmark.fss_terms(sums)
                )
        np.testing.assert_array_equal(result[:, 2], 0)

    def test_quantization_preserves_strong_rank_and_half_coverage(self):
        rank = np.zeros((328, 328), np.float32)
        rank[145:183, 154:167] = 9
        rank[145:183, 167:176] = 16
        frames = [((rank > 0).astype(np.uint8), rank)] * 4
        velocity = np.zeros((2, 328, 328), np.float32)
        velocity[0] = 0.1
        with patch.object(
            learned.tr, "flows", return_value={"rank": velocity, "lk": velocity}
        ):
            x = learned.features(frames)
        p, r = learned.infer(x, {"method": "rank"})
        obs, raw = learned.tr.forecast(frames, velocity, learned.STEPS)
        np.testing.assert_array_equal(p >= 0.5, obs >= 0.5)
        for k in [5, 9]:
            np.testing.assert_array_equal(r >= k, raw >= k)
        np.testing.assert_allclose(p, obs, atol=0.5 / 255)

    def test_network_uses_correct_lead_and_preserves_patch_values(self):
        x = np.zeros((2, 3, 82, 82, learned.CHANNELS), np.uint8)
        weights = np.zeros((1, 10))
        weights[0, -3:] = [-1, 0, 1]
        c = {"method": "single", "layers": [[weights, [0]]]}
        p, _ = learned.infer(x, c)
        expected = 1 / (1 + np.exp([1, 0, -1]))
        np.testing.assert_allclose(p[0, :, 0, 0], expected)
        local, _ = learned.infer(x[1, :, 4:29, 2:27], c)
        np.testing.assert_allclose(p[1, :, 4:29, 2:27], local)

    def test_receipt_boundary_applies_to_every_input(self):
        radar = {k: [[1500, "digest"]] for k in [0, 300, 600, 900]}
        self.assertEqual(list(receipts.available(radar)), [(900, (0, 300, 600, 900))])
        for k in radar:
            self.assertEqual(
                list(receipts.available({**radar, k: [[1501, "late"]]})), []
            )
        with self.assertRaises(ValueError):
            list(receipts.available({**radar, 0: [[100, "early"], [1500, "revision"]]}))

    def test_equal_area_uses_only_rank_budget_and_resolves_ties(self):
        p = np.zeros((2, 82, 82), np.float32)
        p[:, 2, 4] = 0.6
        q = np.zeros_like(p, dtype=np.uint8)
        q[1, 2, :2] = 128
        matched = area.match(p, q)
        np.testing.assert_array_equal(matched.sum(axis=(1, 2)), [0, 2])
        np.testing.assert_array_equal(np.flatnonzero(matched[1, 2]), [0, 4])
