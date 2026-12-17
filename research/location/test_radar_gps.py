import unittest
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import radar_gps as radar
from coast_spatial import motion_kernel, neighborhood


class RadarGPSTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.slot = datetime(2024, 2, 5, 16, 50, tzinfo=UTC)
        folder = radar.ROOT / "research/32-maximum/backfill-cache"
        paths = [
            folder / Path(p).name.removeprefix("IMSRadar4GIS_").replace("_0.png", ".png")
            for _, p in radar.grid.live.frame_schedule(cls.slot)
        ]
        cls.frames = [radar.grid.live.image_fields(path) for path in paths]

    def test_serving_parity_including_boundary_and_coast(self):
        published = radar.grid.build_grid(self.slot, self.frames)
        meta = published["grid"]
        y, x = np.indices((meta["height"], meta["width"]))
        pixels = np.column_stack((x.ravel() + meta["x0"], y.ravel() + meta["y0"]))
        X, p, motion = radar.extract(self.frames, pixels)
        self.assertEqual(X.shape, (pixels.shape[0], 4, len(radar.NAMES)))
        # The archived GPS experiment uses the Phase 59 grid for its references.
        # Only its Now lead is still the live forecast.
        _, controls = radar.parameters()
        for j, lead in enumerate(published["leads"]):
            q = np.asarray(lead["wet_probability"])
            expected = np.concatenate(
                [(1 - q)[..., None], q[..., None] * lead["wet_shares"]], axis=-1
            )
            if j:
                coeff, mix = controls[lead["minutes"]]
                prior = radar.grid.live.compare.study.prior
                wet = prior.growth_probability(X[:,j,radar.NAMES.index("growth")], coeff)
                expected = np.column_stack([1-wet, wet[:,None]*mix])
            np.testing.assert_allclose(p[:, j], expected.reshape(-1, 5), rtol=0, atol=1e-14)
        coast = radar.grid.live.pixel(*radar.grid.live.COAST)
        self.assertEqual(coast, radar.PIXELS[0])
        (idx,) = np.flatnonzero((pixels == coast).all(axis=1))
        cy, cx = y.ravel()[idx] + 2, x.ravel()[idx] + 2
        raw = radar.grid.live.features(self.frames, (2, 5, 8, 14))
        np.testing.assert_array_equal(
            motion[idx], np.stack([raw[k][:, cy, cx] for k in ("vx", "vy")], axis=1)
        )
        patches = np.stack(
            [
                raw[k][:, cy - 12 : cy + 13, cx - 12 : cx + 13]
                for k in ("combined", "rank", "persistence")
            ],
            axis=1,
        )
        q15 = neighborhood(patches)[0]
        expected = np.sum(q15 * motion_kernel(motion[None, idx, 1:])[0, 0])
        self.assertAlmostEqual(X[idx, 1, radar.NAMES.index("refit_motion")], expected)

    def test_dry_sky_has_zero_motion_and_normalized_probabilities(self):
        dry = [(np.zeros_like(mask), np.zeros_like(rank)) for mask, rank in self.frames]
        X, p, motion = radar.extract(dry, radar.PIXELS)
        np.testing.assert_array_equal(motion, 0)
        np.testing.assert_array_equal(X[..., radar.NAMES.index("growth")], 0)
        np.testing.assert_allclose(p.sum(axis=-1), 1)
        np.testing.assert_allclose(
            X[..., radar.NAMES.index("refit_iso")], X[..., radar.NAMES.index("refit_motion")]
        )

    def test_reject_missing_scans_invalid_and_outside_pixels(self):
        with self.assertRaises(ValueError):
            radar.extract(self.frames[:-1], radar.PIXELS)
        mask, strength = self.frames[0]
        bad = strength.copy()
        bad[0, 0] = np.nan
        with self.assertRaises(ValueError):
            radar.extract([(mask, bad), *self.frames[1:]], radar.PIXELS)
        for points in (
            [],
            [radar.ORIGIN - 1],
            [radar.ORIGIN + radar.WIDTH],
            [(461, 463.2)],
            [(1,)],
        ):
            with self.subTest(points=points), self.assertRaises(ValueError):
                radar.extract(self.frames, points)


if __name__ == "__main__":
    unittest.main()
