"""Compare full-grid features to independent point computations."""

import json
import sys
import unittest
from pathlib import Path

if sys.version_info < (3, 12):  # noqa: UP036 - discovery also runs on the Python 3.6 host.
    raise unittest.SkipTest("Motion inference runs in the grid container")

import grid
import numpy as np

from serving import timeline_motion as motion


class MotionTest(unittest.TestCase):
    def test_rejects_unpaired_weights_and_invalid_inputs(self):
        raw = json.loads(Path(motion.__file__).with_suffix(".json").read_bytes())
        for change in [
            {"target_id": "other"},
            {"leads": [5]},
            {"method": "other"},
            {"params": raw["params"][:2]},
            {"scale": [0] * 42},
            {"mean": [float("nan")] * 42},
        ]:
            with self.assertRaises(ValueError):
                motion.validate({**raw, **change})
        with self.assertRaises(ValueError):
            motion.probability(np.full((1, 42), np.nan))

    def test_point_kernel_and_patch_reflect_the_actual_image_edges(self):
        rng = np.random.default_rng(23)
        image = rng.integers(0, 250, size=(82, 82, 15), dtype=np.uint8)
        bank = rng.random((2, 9, 82, 82))
        index = np.arange(-12, 13)

        def reflect(center):
            pos = abs(center + 10 + index)
            return np.minimum(pos, 162 - pos)

        context = motion.patch_features(image)
        for i, lead in enumerate(motion.LEADS):
            actual = motion.trajectory_features(bank, i, lead)
            kernel = np.exp(
                -0.5 * (index[:, None] ** 2 + index**2) / ((lead + 10) / 10) ** 2
            )
            kernel /= kernel.sum()
            for y, x in ((0, 0), (21, 30), (61, 61)):
                window = np.ix_(reflect(y), reflect(x))
                patch = image[window]
                profile = patch[..., 1]
                expected = np.r_[
                    patch[12, 12, 2:14] / 255,
                    profile.max() / 255,
                    profile.std(dtype=np.float32) / 255,
                ]
                np.testing.assert_allclose(context[y, x], expected, atol=1e-7, rtol=0)
                local = [np.sum(a[window] * kernel) for a in bank[:, i]]
                reference = np.sqrt(np.r_[bank[:, i, y + 10, x + 10], local])
                np.testing.assert_allclose(actual[y, x], reference, atol=1e-12, rtol=0)

    def test_training_design_and_inference_match_all_nine_leads(self):
        from importlib import import_module

        phase = import_module("research.72-five-minute.spatial72")
        r = grid.regional
        grid.live.cv2.setNumThreads(1)
        folder = r.RESEARCH / "32-maximum/backfill-cache"
        frames = [
            grid.live.image_fields(folder / f"2024020518{m}.png")
            for m in (25, 30, 35, 40)
        ]
        fields = grid.live.features(frames, (2, 5, 8, 14))
        _, _, actual, _ = r.predict_grid(frames, fields)
        y, x = phase.Y - 10, phase.X - 10
        projected, local = r._echoes(frames, fields)
        area = r._motion_areas(fields, projected, r.LEADS)
        point = np.r_[
            projected[:, :, y + 2, x + 2].ravel(),
            local[y, x],
            np.concatenate([area[h][y, x] for h in r.LEADS]),
        ]
        tr = r.learned.tr
        flow = tr.flows(frames, ["lk", "rank"])
        rank = tr.forecast(frames, flow["rank"], [5, 8, 14])
        combined = tr.forecast(frames, flow["lk"], [5, 8, 14], "combined")
        tracks = np.zeros((1, 3, 3, 4))
        for i, h in enumerate(r.LEADS):
            for j, pair in enumerate((rank, combined)):
                tracks[0, i, j] = r.tracker_features(pair[0][i], pair[1][i], h)[y, x]
        images = r.learned.features(frames)
        summary = np.stack([motion.patch_features(img)[y, x] for img in images])
        context = phase.design(point[None], tracks, summary[None])
        velocity = [
            np.sqrt(
                phase.summarize(tr.forecast(frames, flow[key], phase.STEPS))[
                    phase.LEADS // 5
                ]
            )
            for key in ("rank", "lk")
        ]
        features = np.concatenate([context[0], *velocity], axis=1)
        expected = motion.probability(features)
        np.testing.assert_allclose(
            [actual[str(h)][y][x] for h in motion.LEADS], expected, rtol=0, atol=1e-10
        )
