import sys
import unittest
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from unittest.mock import patch

import numpy as np
import transport as tr

HERE = Path(__file__).resolve().parent


def local_module(path):
    name = f"research.{HERE.name}.{path.stem}" if path.parent == HERE else path.stem
    spec = spec_from_file_location(name, path)
    obj = module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


def sample_frames():
    frames = []
    for i in range(4):
        r = np.zeros((328, 328), np.float32)
        r[155:175, 140 + i * 2 : 165 + i * 2] = 5
        r[142:151, 190 + i * 2 : 201 + i * 2] = 11
        frames.append(((r > 0).astype(np.uint8), r))
    return frames


class ReplayTests(unittest.TestCase):
    def test_reference(self):
        frames = sample_frames()
        steps = (1, 2, 3, 5, 8, 14)
        with patch.object(sys, "path", [str(HERE.parent), *sys.path]):
            features = local_module(HERE.parent / "05-sequence/features.py").features
            reference = features(frames, steps)
        flow = tr.flows(frames, ["lk"])["lk"]
        combined = tr.forecast(frames, flow, steps, "combined")[0]
        np.testing.assert_allclose(
            combined[:, 8:-8, 8:-8], reference["combined"], atol=1e-7
        )

    def test_off_grid_and_bad_inputs(self):
        frames = sample_frames()
        flow = np.full((2, 328, 328), 10, np.float32)
        counts = []
        tr.forecast(frames, flow, [5, 14], support=counts)
        self.assertEqual(counts[0], 0)
        self.assertEqual(counts[1], 82**2 - 65**2)
        for steps in ([], [0], [2, 1], [1, 1], [18]):
            with self.assertRaisesRegex(
                ValueError, "^Expected sorted unique 5-minute steps, 1 through 17$"
            ):
                tr.forecast(frames, flow, steps)
        with self.assertRaisesRegex(ValueError, "^Unknown flow or incomplete quartet$"):
            tr.flows(frames[:-1])
        with self.assertRaisesRegex(ValueError, "^Unknown flow or incomplete quartet$"):
            tr.flows(frames, ["unknown"])
        with self.assertRaisesRegex(ValueError, "^unknown$"):
            tr.forecast(frames, flow, [1], "unknown")
        for index in (0, 1):
            first = list(frames[0])
            first[index] = first[index][1:]
            with self.assertRaisesRegex(ValueError, "^Wrong input shape$"):
                tr.flows([tuple(first), *frames[1:]], ["still"])

    def test_future_access_happens_after_forecasts(self):
        replay = local_module(HERE / "replay.py")
        t = 1000
        calls = []

        def generator(*args):
            calls.append("predict")
            yield (
                np.zeros((2, 82, 82), np.float32),
                np.zeros((2, 82, 82), np.float32),
                [0, 0],
            )
            calls.append("finished")

        def read(k):
            calls.append(k)
            return sample_frames()[0]

        with (
            patch.object(replay, "predict", generator),
            patch.object(replay, "read", read),
            patch.object(replay, "index", return_value={1010: {}}),
        ):
            stats, obs, *_ = replay.issue(t, ["still"], [1, 2])
        self.assertEqual(calls, [985, 990, 995, 1000, "predict", "finished", 1010])
        self.assertTrue(np.isnan(stats[0, 0]).all())
        self.assertTrue((obs[1] == -1).all())
        self.assertTrue(np.isfinite(stats[0, 1]).all())

    def test_selection_guardrails(self):
        replay = local_module(HERE / "replay.py")
        with patch.dict(sys.modules, {"replay": replay}):
            select = local_module(HERE / "report.py").choose
        base = {"fss": 0.5, "brier": 0.1, "core_csi": 0.3, "central_csi": 0.2}
        rows = {
            "combined": base,
            "still": {**base, "fss": 0.4},
            "rank": {**base, "fss": 0.7, "core_csi": 0.28},
        }
        self.assertEqual(select(rows)["name"], "combined")
        self.assertEqual(select(rows)["maximum"], "rank")
        rows["rank"]["core_csi"] = 0.3
        self.assertEqual(select(rows)["name"], "rank")


def uniform_flow(dx, dy):
    return np.broadcast_to(np.array([dx, dy], np.float32)[:, None, None], (2, 328, 328))


def impulse():
    rank = np.zeros((328, 328), np.float32)
    rank[164, 164] = 10
    return [(np.zeros_like(rank, np.uint8), np.zeros_like(rank)) for _ in range(3)] + [
        ((rank > 0).astype(np.uint8), rank)
    ]


class MotionTests(unittest.TestCase):
    def test_standalone_variants_request_only_their_motion_inputs(self):
        frames = sample_frames()
        with patch.object(tr, "velocity", wraps=tr.velocity) as shift:
            for name in ("smooth", "guard"):
                only = tr.flows(frames, [name])
                self.assertEqual(list(only), [name])
                np.testing.assert_allclose(only[name][:, 155, 146], [2, 0], atol=0.01)
                self.assertEqual(shift.call_count, int(name == "guard"))

    def test_farneback_uses_the_last_two_masks_and_caps_each_axis(self):
        frames = sample_frames()
        field = np.zeros((328, 328, 2), np.float32)
        field[103, 165] = [-15, 14]
        with patch.object(
            tr.cv2, "calcOpticalFlowFarneback", return_value=field
        ) as estimate:
            flow = tr.flows(frames, ["farneback"])["farneback"]
        past, current, *params = estimate.call_args.args
        np.testing.assert_array_equal(past, frames[2][0] * 255)
        np.testing.assert_array_equal(current, frames[3][0] * 255)
        self.assertEqual(params, [None, 0.5, 3, 21, 3, 5, 1.2, 0])
        np.testing.assert_array_equal(flow[:, 103, 165], [-10, 10])

    def test_all_flows_follow_the_moving_corner_except_persistence(self):
        flows = tr.flows(sample_frames())
        self.assertEqual(
            set(flows), {"still", "lk", "rank", "guard", "smooth", "shift", "farneback"}
        )
        for name, flow in flows.items():
            self.assertEqual(flow.shape, (2, 328, 328))
            self.assertEqual(flow.dtype, np.float32)
            np.testing.assert_allclose(
                flow[:, 155, 146], [0 if name == "still" else 2, 0], atol=0.01
            )
        clear = tr.estimate_flow([np.zeros((12, 14), np.uint8)] * 3)
        self.assertEqual(clear.shape, (2, 12, 14))
        self.assertEqual(clear.dtype, np.float32)
        self.assertFalse(clear.any())

    def test_flow_history_alignment_and_round_trip_threshold(self):
        frames = sample_frames()
        masks, ranks = zip(*frames)
        current = uniform_flow(3, 1)
        previous = np.zeros_like(current)
        previous[:, 159, 157] = [14, -13]
        reverse = np.zeros_like(current)
        reverse[:, 161, 163] = [-1, -1]
        reverse[:, 161, 164] = [-0.9, -1]
        # Prescribe the external LK estimates to put two neighboring cells on opposite sides of the guard.
        with patch.object(
            tr, "dense_lucaskanade", side_effect=[current, current, previous, reverse]
        ) as lk:
            flows = tr.flows(frames, ["rank", "guard", "smooth"])
        self.assertEqual(set(flows), {"rank", "guard", "smooth"})
        for call, images in zip(
            lk.call_args_list,
            (masks[1:], np.array(ranks[1:]) / 16, masks[:3], masks[:0:-1]),
            strict=True,
        ):
            np.testing.assert_array_equal(
                call.args[0], np.array(images, dtype=np.float32), strict=True
            )
        np.testing.assert_equal(flows["smooth"][:, 160, 160], [6.5, -4.5])
        np.testing.assert_equal(flows["guard"][:, 160, 160], [3, 1])
        np.testing.assert_equal(flows["guard"][:, 160, 161], [2, 0])

    def test_default_trajectory_tracks_the_scoring_grid_at_fractional_speeds(self):
        y, x = np.mgrid[123:205, 123:205]
        path = tr.trajectory(uniform_flow(0.25, -0.5), [1, 3])
        for step, (actual_step, sx, sy) in zip([1, 3], path, strict=True):
            self.assertEqual(actual_step, step)
            np.testing.assert_array_equal(sx, x - step / 4)
            np.testing.assert_array_equal(sy, y + step / 2)

    def test_support_counts_only_exits_and_replicates_the_closest_edge(self):
        for speed in (-8, 8):
            counts = []
            tr.forecast(impulse(), uniform_flow(speed, 0), [16], support=counts)
            self.assertEqual(counts, [5 * 82])
        for speed in (-7.25, 7.25):
            frames = impulse()
            edge = -1 if speed < 0 else 0
            frames[-1][0][:, edge] = 1
            frames[-1][1][:, edge] = 8
            for variant in ("pure", "adaptive"):
                counts = []
                _, rank = tr.forecast(
                    frames, uniform_flow(speed, 0), [16, 17], variant, support=counts
                )
                self.assertEqual(counts, [0, 82])
                np.testing.assert_equal(rank[-1, :, edge], 8)
        for speed in (-8.25, 8.25):
            counts = []
            tr.forecast(impulse(), uniform_flow(0, speed), [16], support=counts)
            self.assertEqual(counts, [9 * 82])

    def test_residual_adds_early_growth_and_decays_each_three_steps(self):
        frames = impulse()
        zero = uniform_flow(0, 0)
        residual, _ = tr.forecast(frames, zero, [1, 4], "residual")
        combined, _ = tr.forecast(frames, zero, [1, 4], "combined")
        self.assertEqual(residual.dtype, np.float32)
        # A single new echo contributes one unit of mass before growth.
        np.testing.assert_allclose(residual.sum(axis=(1, 2)), [1.5, 1.25], atol=1e-6)
        np.testing.assert_allclose(combined.sum(axis=(1, 2)), [1, 1.25], atol=1e-6)
        np.testing.assert_equal(residual[1], combined[1])
        at_three = tr.forecast(frames, zero, [3], "combined")[0]
        self.assertAlmostEqual(float(at_three.sum()), 1 + 0.5 * 2 ** (-2 / 3), places=6)
        correction = residual[0] - residual[1]
        np.testing.assert_allclose(correction[41, 44], correction[44, 41], rtol=1e-6)
        self.assertAlmostEqual(
            float(correction[44, 41] / correction[41, 41]), np.exp(-0.5), places=6
        )

    def test_residual_uses_motion_from_before_the_last_scan(self):
        frames = impulse()
        frames[-2][0][166, 163] = 1
        with patch.object(
            tr, "estimate_flow", return_value=uniform_flow(1, -2)
        ) as flow:
            prob, _ = tr.forecast(frames, uniform_flow(0, 0), [1], "residual")
        history = flow.call_args.args[0]
        np.testing.assert_array_equal(history, [frame[0] for frame in frames[:3]])
        self.assertAlmostEqual(float(prob.sum()), 1, places=6)
        self.assertEqual(prob[0, 40, 41], prob[0, 42, 41])

    def test_fractional_prior_splits_the_residual_between_adjacent_cells(self):
        frames = impulse()
        frames[-2] = frames[-1]

        def residual(dx):
            with patch.object(tr, "estimate_flow", return_value=uniform_flow(dx, 0)):
                return tr.forecast(frames, uniform_flow(0, 0), [1], "residual")[0]

        expected = 0.75 * residual(0) + 0.25 * residual(1)
        np.testing.assert_allclose(residual(0.25), expected, atol=1e-8)

    def test_blurred_forecasts_keep_visible_echoes_just_beyond_the_crop(self):
        for variant, step, dx in (
            ("adaptive", 2, 0),
            ("blur", 1, 7),
            ("residual", 1, 0),
        ):
            frames = impulse()
            frames[-1][0][164, 122 - dx] = 1
            # A steady echo isolates the blur from growth in the residual path.
            frames[-2] = frames[-1]
            with patch.object(tr, "estimate_flow", return_value=uniform_flow(0, 0)):
                prob, _ = tr.forecast(frames, uniform_flow(dx, 0), [step], variant)
            self.assertGreater(prob[0, 41, 0], 0, variant)
            self.assertGreater(prob[0, 41, 0], prob[0, 41, 1], variant)

    def test_long_lead_blur_limits_support_to_twenty_extra_pixels(self):
        for distance in (20, 21):
            frames = impulse()
            frames[-1][0][164, 123 - distance] = 1
            prob, _ = tr.forecast(frames, uniform_flow(0, 0), [17], "adaptive")
            self.assertEqual(prob[0, 41, 0] > 0, distance == 20)

    def test_trend_uses_upstream_change_clipping_and_three_scan_half_life(self):
        frames = impulse()
        frames[-2][0][165, 162:165] = 1
        frames[-2][1][165, 162:165] = [4, 4, 10]
        frames[-1][1][164, 164:167] = [8, 1, 16]
        frames[-1][0][164, 164:167] = 1
        prob, rank = tr.forecast(frames, uniform_flow(2, -1), [1, 4], "trend")
        np.testing.assert_equal(rank[0, 40, 43:46], [10, 0, 16])
        np.testing.assert_equal(rank[1, 37, 49:52], [9, 0.25, 16])
        np.testing.assert_equal(prob[1, 37, 49:52], [1, 0.25, 1])

    def test_spread_deposits_five_equally_weighted_translations(self):
        flags = []
        prob, rank = tr.forecast(
            impulse(), uniform_flow(4, 3), [4], "spread", support=flags
        )
        self.assertEqual(flags, [0] * 5)
        expected = np.zeros((82, 82))
        for scale, turn in ((1, 0), (0.85, 0), (1.15, 0), (1, 10), (1, -10)):
            angle = np.arctan2(3, 4) + np.radians(turn)
            x, y = 41 + 20 * scale * np.array([np.cos(angle), np.sin(angle)])
            # OpenCV quantizes bilinear interpolation weights to 1/32 of a pixel.
            x, y = np.round(np.array([x, y]) * 32) / 32
            for i in (int(x), int(x) + 1):
                for j in (int(y), int(y) + 1):
                    expected[j, i] += (1 - abs(x - i)) * (1 - abs(y - j)) / 5
        np.testing.assert_allclose(prob[0], expected, atol=1e-7)
        np.testing.assert_allclose(rank[0], expected * 10, atol=1e-6)

    def test_saturated_blur_stays_within_scoreable_bounds(self):
        frames = impulse()
        frames[-1][0].fill(1)
        frames[-1][1].fill(16)
        # A normalized float32 kernel can still overshoot by one rounding step.
        prob, rank = tr.forecast(frames, uniform_flow(1, 0), [3, 6, 12], "blur")
        for field, ceiling in ((prob, 1), (rank, 16)):
            self.assertTrue((field <= ceiling).all())
            np.testing.assert_allclose(field, ceiling, rtol=1e-6)

    def test_displacement_blur_and_capped_lead_blur(self):
        prob, rank = tr.forecast(impulse(), uniform_flow(4, 3), [4], "blur")
        variance = 20**2 * (0.15**2 + 2 - 2 * np.cos(np.radians(10))) / 5
        self.assertAlmostEqual(
            float(prob[0, 53, 59] / prob[0, 53, 57]), np.exp(-2 / variance), places=6
        )
        np.testing.assert_allclose(prob[0, 55, 57], prob[0, 53, 59], rtol=1e-6)
        np.testing.assert_allclose(rank, 10 * prob, atol=1e-6)
        prob, rank = tr.forecast(impulse(), uniform_flow(0, 0), [2, 17], "adaptive")
        for i, width in enumerate((1.3, 9)):
            np.testing.assert_allclose(prob[i, 43, 41], prob[i, 41, 43], rtol=1e-6)
            self.assertAlmostEqual(
                float(prob[i, 41, 43] / prob[i, 41, 41]),
                np.exp(-2 / width**2),
                places=6,
            )
            self.assertEqual(rank[i, 41, 41], 10)
