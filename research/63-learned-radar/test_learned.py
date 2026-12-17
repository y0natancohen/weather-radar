import unittest
from unittest.mock import patch

import area
import learned
import measure
import numpy as np
import receipts
from scipy.ndimage import gaussian_filter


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
                # OpenCV's squared norm can be a few ulps off an integer on x86.
                reference = measure.benchmark.fss_terms(sums)
                counts = np.rint(reference)
                np.testing.assert_allclose(reference, counts, rtol=0, atol=1e-7)
                np.testing.assert_array_equal(result[i, j], counts)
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
        np.testing.assert_allclose(r, np.floor(15 * raw) / 15)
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


class TestLearnedProjection(unittest.TestCase):
    def test_two_translating_echoes_reproduce_all_radar_channels(self):
        frames = []
        for t in range(-3, 1):
            rank = np.zeros((328, 328), np.float32)
            rank[164 - 3 * t : 185 - 3 * t, 141 + 2 * t : 154 + 2 * t] = 9
            rank[111 - 3 * t : 138 - 3 * t, 97 + 2 * t : 115 + 2 * t] = 16
            frames.append(((rank > 0).astype(np.uint8), rank))
        speed = np.empty((2, 328, 328), np.float32)
        speed[0], speed[1] = 2, -3
        alternate = np.empty_like(speed)
        alternate[0], alternate[1] = -1, -2
        with (
            patch.object(
                learned.tr, "flows", return_value={"rank": speed, "lk": alternate}
            ) as flow,
            patch.object(learned.tr, "sample", wraps=learned.tr.sample) as sample,
        ):
            actual = learned.features(frames)
        # Remapping in float64 can change byte rounding at half boundaries.
        for call in sample.call_args_list:
            self.assertEqual(call.args[0].dtype, np.float32)
        # Unused motion estimators must stay off the production path.
        self.assertCountEqual(flow.call_args.args[1], ["rank", "lk"])
        self.assertEqual(actual.dtype, np.uint8)
        self.assertEqual(actual.shape, (3, 82, 82, 15))

        def crop(a, sigma=0):
            # The model was trained with a 24-pixel halo. Reflect only outside it.
            patch = a[99:229, 99:229].astype(float)
            if sigma:
                patch = gaussian_filter(patch, sigma, mode="mirror")
            return patch[24:-24, 24:-24]

        latest = rank > 0
        for j, steps in enumerate((5, 8, 14)):
            shifted = np.roll(rank, (-3 * steps, 2 * steps), axis=(0, 1))
            wet = shifted > 0
            alternate_wet = np.roll(latest, (-2 * steps, -steps), axis=(0, 1))
            # Constant velocity makes the first and last scans coincide after projection.
            expected = [
                crop(wet),
                crop(shifted) / 17,
                *(crop(wet, width) for width in [2, 5, 10]),
                *(crop(shifted, width) / 17 for width in [3, 10]),
                *(crop(alternate_wet, width) for width in [2, 6]),
                *(crop(latest, width) for width in [4, 10]),
                crop(wet, 4),
                np.full((82, 82), min(1, steps * np.sqrt(10) / 30)),
                crop(alternate_wet, 12),
                crop(alternate_wet),
            ]
            np.testing.assert_allclose(
                actual[j], 255 * np.stack(expected, axis=-1), rtol=0, atol=0.501
            )

    def test_blank_quartet_and_missing_scan_are_distinct(self):
        clear = np.zeros((328, 328), np.uint8), np.zeros((328, 328), np.float32)
        x = learned.features([clear] * 4)
        self.assertEqual(x.dtype, np.uint8)
        np.testing.assert_array_equal(x, 0)
        with self.assertRaises(ValueError):
            learned.features([clear] * 3)

    def test_missing_trajectory_cannot_silently_fill_a_horizon_with_zeros(self):
        wet = np.ones((328, 328), np.uint8), np.ones((328, 328), np.float32)
        vector = np.zeros((2, 328, 328), np.float32)
        path = list(learned.tr.trajectory(vector, [5, 8, 14], 24))
        with (
            patch.object(
                learned.tr, "flows", return_value={"rank": vector, "lk": vector}
            ),
            patch.object(learned.tr, "trajectory", side_effect=[path, path[:-1]]),
            self.assertRaises(ValueError),
        ):
            learned.features([wet] * 4)

    def test_training_samples_have_normalized_channels_and_one_hot_leads(self):
        samples = np.arange(2 * 3 * 4 * 15, dtype=np.uint8).reshape(2, 3, 4, 15)
        for method, width in (("single", 7), ("dual", 15)):
            x = learned.design(samples, method)
            self.assertEqual(x.dtype, np.float32)
            np.testing.assert_array_equal(
                learned.design(samples[:, :, 0], method), x[:, :, 0]
            )
            self.assertEqual(x.shape, (2, 3, 4, width + 3))
            for j in range(3):
                np.testing.assert_allclose(
                    x[:, j, :, :width], samples[:, j, :, :width] / 255
                )
                np.testing.assert_array_equal(
                    x[:, j, :, width:], np.tile(np.eye(3)[j], (2, 4, 1))
                )
        for shape in ((3, 15), (1, 2, 15), (1, 3, 14), (1, 3, 16)):
            with (
                self.subTest(shape=shape),
                self.assertRaisesRegex(ValueError, "three horizons"),
            ):
                learned.design(np.zeros(shape, np.uint8), "dual")

    def test_continuous_alternatives_keep_unblurred_rank(self):
        x = np.zeros((3, 2, 2, 15), np.uint8)
        x[..., :5] = [11, 135, 29, 44, 251]
        for method, byte in (
            ("rank", 11),
            ("smooth2", 29),
            ("smooth5", 44),
            ("smooth10", 251),
        ):
            p, r = learned.infer(x, {"method": method})
            self.assertEqual(p.dtype, np.float32)
            self.assertEqual(r.dtype, np.float32)
            np.testing.assert_allclose(p, byte / 255)
            np.testing.assert_array_equal(r, 9)

    def test_dual_network_relu_and_signed_logits_are_pixelwise(self):
        x = np.zeros((3, 1, 3, 15), np.uint8)
        x[..., 14] = [0, 51, 255]
        x[..., 1] = 120
        w = np.zeros((2, 18))
        w[:, 14] = [-5, 5]
        model = {
            "method": "dual",
            "layers": [[w, [2, -1]], [[[-1, 1], [2, -2]], [1, -1]], [[[1, -2]], [-1]]],
        }
        p, r = learned.infer(x, model)
        # Negative pre-activations in both hidden layers expose any skipped ReLU.
        self.assertEqual(p.dtype, np.float32)
        self.assertEqual(r.dtype, np.float32)
        expected = 1 / (1 + np.exp([7, 3, -4]))
        np.testing.assert_allclose(p, np.tile(expected, (3, 1, 1)), rtol=1e-6)
        np.testing.assert_array_equal(r, 8)
        model["layers"][-1] = [[[0, 0]], [-1000]]
        with np.errstate(over="raise"):
            p, _ = learned.infer(x, model)
        np.testing.assert_allclose(p, np.exp(-60), rtol=1e-6)
