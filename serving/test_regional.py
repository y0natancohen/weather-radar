import sys
import unittest
from unittest.mock import patch

if sys.version_info < (3, 12):  # noqa: UP036 — host-side discovery runs outside the container.
    raise unittest.SkipTest("Grid projections require the Python 3.12 environment")

import grid
import numpy as np
import regional


class RegionalTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        grid.live.cv2.setNumThreads(1)
        source = regional.RESEARCH / "32-maximum/backfill-cache"
        cls.frames = [
            grid.live.image_fields(source / f"2024020518{m}.png")
            for m in (25, 30, 35, 40)
        ]
        cls.fields = grid.live.features(cls.frames, (2, 5, 8, 14))

    def test_grid_matches_one_location_design(self):
        x, y = np.asarray(grid.live.pixel(*grid.live.COAST)) - grid.live.CENTER + 31
        u, v = x + 2, y + 2

        def echo(values):
            return [np.sqrt(float(values[0])), *values[1:]]

        def at(i):
            return echo(
                [self.fields[k][i, v, u] for k in ("combined", "rank", "persistence")]
            )

        now = at(0)
        local = []
        for _, rank in self.frames[-1:-3:-1]:
            iy, ix = regional.GRID[v], regional.GRID[u]
            local.append(
                np.sqrt(rank[iy - 1 : iy + 2, ix - 1 : ix + 2].mean(dtype=float))
            )
        velocity = np.column_stack([self.fields[k][1:, v, u] for k in ("vx", "vy")])
        weights = regional.motion_kernel(velocity[None])[0, 2]
        area = echo(
            [
                np.sum(weights * self.fields[k][3, v - 12 : v + 13, u - 12 : u + 13])
                for k in ("combined", "rank", "persistence")
            ]
        )
        tr = regional.learned.tr
        flows = tr.flows(self.frames, ["rank", "lk"])
        scores, _ = regional.learned.infer(
            regional.learned.features(self.frames), regional.model()["dual"]
        )

        def tracks(lead):
            if lead == 30:
                p, r = tr.forecast(self.frames, flows["lk"], [8], "combined")
                p = p[0].astype(float)
            else:
                _, r = tr.forecast(self.frames, flows["rank"], [14])
                p = scores[2]
            weight = regional.NEIGHBORHOOD[regional.LEADS.index(lead)]
            r = r[0].astype(float)
            a, b = y + 10, x + 10
            region = np.s_[a - 12 : a + 13, b - 12 : b + 13]
            return [
                np.sqrt(p[a, b]),
                np.sqrt(r[a, b]),
                np.sqrt(np.sum(weight * p[region])),
                np.sqrt(np.sum(weight * r[region])),
            ]

        expected = {
            15: [1, *at(1), *now],
            30: [1, *at(2), *now, *local, *tracks(30)],
            60: [1, *at(3), *now, *local, *area, *tracks(60)],
        }
        rows = regional.design(self.frames, self.fields)
        for h, row in expected.items():
            self.assertEqual(rows[h].shape, (62, 62, len(row)))
            np.testing.assert_allclose(rows[h][y, x], row, atol=1e-12, rtol=0)

    def test_moving_echoes_use_asymmetric_leads_and_only_the_fitted_flows(self):
        tr = regional.learned.tr
        # The live budget only covers LK. Running the full research flow bank
        # would also estimate dense Farneback, reverse flow and global shifts.
        with patch.object(
            tr.cv2,
            "calcOpticalFlowFarneback",
            side_effect=AssertionError("Unused flow requested"),
        ):
            middle, late = regional.projections(self.frames)
        velocity = tr.flows(self.frames, ["lk", "rank"])
        # Account for ten minutes of receipt latency in both target times.
        coverage, rank = tr.forecast(self.frames, velocity["lk"], [8, 9], "combined")
        pure, _ = tr.forecast(self.frames, velocity["lk"], [8])
        _, strength = tr.forecast(self.frames, velocity["rank"], [14, 15])
        grid_area = np.s_[10:-10, 10:-10]
        self.assertGreater(np.max(np.abs((coverage[0] - pure[0])[grid_area])), 0.1)
        self.assertGreater(np.max(np.abs((coverage[0] - coverage[1])[grid_area])), 0.1)
        self.assertGreater(np.max(np.abs((strength[0] - strength[1])[grid_area])), 1)
        np.testing.assert_array_equal(
            middle[..., 0], np.sqrt(coverage[0][grid_area].astype(float))
        )
        np.testing.assert_array_equal(
            middle[..., 1], np.sqrt(rank[0][grid_area].astype(float))
        )
        np.testing.assert_array_equal(
            late[..., 1], np.sqrt(strength[0][grid_area].astype(float))
        )

    def test_local_rank_uses_centered_three_by_three_in_double_precision(self):
        frames = [(np.zeros_like(m), np.zeros_like(rank)) for m, rank in self.frames]
        frames[-1][1][133, 133] = 7
        frames[-2][1][194, 194] = 11
        for mask, rank in frames:
            mask[:] = rank > 0
        fields = {k: np.zeros_like(a) for k, a in self.fields.items()}
        empty = np.zeros((62, 62, 4))
        with patch.object(regional, "projections", return_value=(empty, empty)):
            rows = regional.design(frames, fields)
        expected = np.zeros((62, 62, 2))
        expected[:2, :2, 0] = np.sqrt(7 / 9)
        expected[-2:, -2:, 1] = np.sqrt(11 / 9)
        for h in (30, 60):
            np.testing.assert_array_equal(rows[h][..., 7:9], expected)

    def test_motion_area_reflects_both_margins_around_original_projection(self):
        y, x = np.indices((66, 66))
        projected = np.zeros((4, 3, 66, 66))
        projected[3] = np.stack([y / 65, (3 * x + y) % 17, (x > y).astype(float)])
        fields = {k: np.zeros((4, 66, 66)) for k in ("vx", "vy")}
        fields["vx"][3] = x / 10
        fields["vy"][3] = -y / 8
        actual = regional.motion_area(fields, projected)

        def reflect(index):
            positions = np.abs(index + np.arange(-12, 13))
            return np.minimum(positions, 130 - positions)

        for row, col in [(0, 0), (1, 59), (61, 0), (61, 61)]:
            v, u = row + 2, col + 2
            velocity = np.array([[u / 10, -v / 8]])
            kernel = regional.motion_kernel(velocity[None])[0, 2]
            patch_values = projected[3][:, reflect(v)[:, None], reflect(u)]
            expected = np.sum(kernel * patch_values, axis=(1, 2))
            np.testing.assert_allclose(actual[row, col], expected, rtol=0, atol=1e-12)

    def test_coverage_precision_matches_training_by_lead(self):
        coverage = np.full((82, 82), 0.37, dtype=np.float32)
        rank = np.full_like(coverage, 7)
        point = coverage[31, 41]
        self.assertNotEqual(float(np.sqrt(point)), np.sqrt(float(point)))
        for lead in (30, 60):
            values = regional.tracker_features(coverage, rank, lead, neural=lead == 60)
            expected = np.sqrt(point) if lead == 60 else np.sqrt(float(point))
            self.assertEqual(values[21, 31, 0], expected)
            self.assertEqual(values[21, 31, 1], np.sqrt(7.0))

    def test_projection_corners_reflect_only_beyond_available_data(self):
        coverage = np.zeros((82, 82), np.float32)
        rank = np.zeros_like(coverage)
        coverage[0, 0] = 1
        rank[-1, -1] = 9
        for h in (30, 60):
            values = regional.tracker_features(coverage, rank, h)
            weights = regional.NEIGHBORHOOD[regional.LEADS.index(h)]
            self.assertAlmostEqual(values[0, 0, 2] ** 2, weights[2, 2])
            self.assertAlmostEqual(values[-1, -1, 3] ** 2, 9 * weights[-3, -3])
            np.testing.assert_array_equal(values[31, 31], 0)
            uniform = regional.tracker_features(
                np.ones_like(coverage), np.full_like(rank, 9), h
            )
            np.testing.assert_allclose(
                uniform, np.broadcast_to([1, 3, 1, 3], uniform.shape)
            )

    def test_each_fit_reconstructs_the_five_class_forecast(self):
        rows = regional.design(self.frames, self.fields)
        with patch.object(regional, "design", return_value=rows):
            result = regional.predict(self.frames, self.fields)
        for h in (15, 30, 60):
            p, shares = result[h]
            logits = rows[h] @ regional.model()["coefficients"][str(h)]
            masses = np.exp(logits)
            expected = masses / masses.sum(axis=-1, keepdims=True)
            actual = np.concatenate(
                [(1 - p)[..., None], p[..., None] * shares], axis=-1
            )
            np.testing.assert_allclose(actual, expected, atol=1e-14)
            np.testing.assert_allclose(shares.sum(axis=-1), 1)

    def test_missing_or_invalid_fields_stop_active_prediction(self):
        with self.assertRaisesRegex(ValueError, "Missing projections"):
            regional.predict(self.frames, None)
        with self.assertRaisesRegex(ValueError, "Invalid regional radar"):
            regional.predict(
                self.frames,
                {**self.fields, "rank": np.full_like(self.fields["rank"], np.nan)},
            )

    def test_missing_rank_flow_fails_before_issuing_forecast(self):
        with self.assertRaisesRegex(ValueError, "incomplete quartet"):
            regional.predict(self.frames[:3], self.fields)

    def test_earlier_echoes_do_not_require_current_projections(self):
        blank = [
            (np.zeros_like(m), np.zeros_like(rank)) for m, rank in self.frames[-2:]
        ]
        frames = self.frames[:2] + blank
        self.assertTrue(frames[1][0].any())
        fields = {k: np.zeros_like(a) for k, a in self.fields.items()}
        with patch.object(
            regional, "projections", return_value=(np.zeros((62, 62, 4)),) * 2
        ):
            implicit = regional.design(frames, None)
            explicit = regional.design(frames, fields)
        for h in regional.LEADS:
            np.testing.assert_array_equal(implicit[h], explicit[h])

    def test_clear_sequence_retains_neural_prior_and_zero_transport(self):
        frames = [(np.zeros_like(m), np.zeros_like(rank)) for m, rank in self.frames]
        forecasts = regional.design(frames, None)
        for h, row in forecasts.items():
            np.testing.assert_array_equal(row[..., 0], 1)
            if h == 60:
                np.testing.assert_array_equal(row[..., 1:-4], 0)
                np.testing.assert_array_equal(row[..., -3::2], 0)
                self.assertTrue((row[..., -4::2] > 0).all())
            else:
                np.testing.assert_array_equal(row[..., 1:], 0)

    @patch.object(regional, "model")
    def test_invalid_logits_stop_prediction(self, model):
        rows = {h: np.zeros((1, 1, d)) for h, d in [(15, 7), (30, 13), (60, 16)]}
        with patch.object(regional, "design", return_value=rows):
            for shape, reason in [
                ((16, 5), "Non-finite"),
                ((15, 5), "Invalid regional coefficients"),
            ]:
                coeff = {
                    str(h): np.zeros((row.shape[-1], 5)) for h, row in rows.items()
                }
                coeff["60"] = np.full(shape, np.nan)
                model.return_value = {"coefficients": coeff}
                with self.assertRaisesRegex(ValueError, reason):
                    regional.predict(self.frames, self.fields)

    def test_transition_design_matches_direct_radar_samples_and_reflection(self):
        rows, early, late = regional.transition_design(self.frames, self.fields)
        for h, old in regional.design(self.frames, self.fields).items():
            np.testing.assert_array_equal(rows[h], old)
        self.assertEqual(early.shape, (62, 62, 24))
        self.assertEqual(late.shape, early.shape)
        tr = regional.learned.tr
        flow = tr.flows(self.frames, ["rank", "lk"])
        rank = tr.forecast(self.frames, flow["rank"], [5, 14])
        lk = tr.forecast(self.frames, flow["lk"], [5, 14], "combined")
        dual, _ = regional.learned.infer(
            regional.learned.features(self.frames), regional.model()["dual"]
        )

        def reflect(n, center):
            v = np.abs(center + np.arange(-12, 13))
            return np.minimum(v, 2 * n - 2 - v)

        coast = np.subtract(grid.live.pixel(*grid.live.COAST), grid.live.CENTER) + 31
        for x, y in (coast, (0, 0), (61, 0), (0, 61), (61, 61), (31, 0), (30, 31)):
            u, v = x + 2, y + 2
            projected = np.stack(
                [self.fields[k] for k in ("combined", "rank", "persistence")], axis=1
            )
            velocity = np.stack(
                [self.fields[k][1:, v, u] for k in ("vx", "vy")], axis=-1
            )
            for k, inputs in ((0, early), (2, late)):
                weights = regional.motion_kernel(velocity[None])[0, k]
                raw = projected[k + 1][:, reflect(66, v)[:, None], reflect(66, u)]
                area = (weights * raw).sum(axis=(1, 2))
                a, b = regional.GRID[v], regional.GRID[u]
                local = [
                    r[a - 1 : a + 2, b - 1 : b + 2].mean(dtype=float)
                    for _, r in self.frames[-1:-3:-1]
                ]
                checks = []
                for pair in (rank, lk, (dual,)):
                    images = np.stack(
                        [img[k if len(pair) == 1 else k // 2] for img in pair]
                    )
                    patch = images[:, reflect(82, y + 10)[:, None], reflect(82, x + 10)]
                    pt = patch[:, 12, 12]
                    point = np.sqrt(pt) if len(pair) == 1 else np.sqrt(pt.astype(float))
                    checks.extend(point)
                    checks.extend(
                        np.sqrt((patch * regional.NEIGHBORHOOD[k]).sum(axis=(1, 2)))
                    )
                expected = np.r_[
                    np.eye(3)[k],
                    projected[0, :, v, u],
                    local,
                    projected[k + 1, :, v, u],
                    area,
                    checks,
                ]
                np.testing.assert_allclose(inputs[y, x], expected, atol=1e-12, rtol=0)

    def test_transition_retains_shares_and_quiet_prior(self):
        quiet = [(np.zeros_like(m), np.zeros_like(r)) for m, r in self.frames]
        for frames, fields in ((self.frames, self.fields), (quiet, None)):
            rows, early, late = regional.transition_design(frames, fields)
            if fields is None:
                np.testing.assert_array_equal(early[..., 1:-2], 0)
                self.assertTrue((early[..., -2:] > 0).all())
            forecasts, base = regional.predict_with_base(frames, fields)
            for h, (wet, shares) in regional.predict(frames, fields).items():
                np.testing.assert_array_equal(base[h][0], wet)
                np.testing.assert_array_equal(base[h][1], shares)
                np.testing.assert_array_equal(forecasts[h][1], shares)
                self.assertTrue(np.all((forecasts[h][0] >= 0) & (forecasts[h][0] <= 1)))
            hour = regional.transitions.neural_probability(late.reshape(-1, 24))
            np.testing.assert_array_equal(forecasts[60][0], hour.reshape(62, 62))
            p = regional.transitions.neural_probability(early.reshape(-1, 24))
            np.testing.assert_allclose(
                forecasts[15][0], 0.25 * base[15][0] + 0.75 * p.reshape(62, 62)
            )
            p = regional.transitions.conditional(rows[30][..., 1:].reshape(-1, 12))
            np.testing.assert_allclose(forecasts[30][0], p.reshape(62, 62))
        with self.assertRaisesRegex(ValueError, "Missing projections"):
            regional.predict_with_base(self.frames, None)
