from datetime import datetime, timezone, timedelta
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

if sys.version_info < (3, 12):
    raise unittest.SkipTest("Radar grid generation uses the Python 3.12 research environment")

import grid


class GridTest(unittest.TestCase):
    def setUp(self):
        self.slot = datetime(2024,2,5,16,50,tzinfo=timezone.utc)
        folder = grid.ROOT/"research/32-maximum/backfill-cache"
        paths = [folder / Path(p).name.removeprefix("IMSRadar4GIS_").replace("_0.png",".png")
                 for _,p in grid.live.frame_schedule(self.slot)]
        self.frames = [grid.live.image_fields(path) for path in paths]

    def test_wet_snapshot_uses_each_projection_and_calibration(self):
        result = grid.build_grid(self.slot, self.frames)
        geometry = result["grid"]
        col,row = grid.live.pixel(*grid.live.COAST)
        xy = row-geometry["y0"], col-geometry["x0"]
        now, lead15, lead30, lead60 = result["leads"]
        import champion
        self.assertEqual(now["target_time"], result["issue_time"])
        fields = grid.live.features(self.frames, (2,))
        coverage, rank, persistence = (fields[key][0, 2:-2, 2:-2].astype(float)
                                       for key in ("combined", "rank", "persistence"))
        self.assertTrue(((rank > 0) & (persistence > 0)).any())
        intercept, growth_weight, rank_weight, prior_weight, latest, previous = grid.nowcast.coefficients()
        windows = grid.np.lib.stride_tricks.sliding_window_view
        cells = grid.np.ix_(grid.GRID[2:-2]-1, grid.GRID[2:-2]-1)
        local = [windows(frame[1], (3, 3))[cells].mean(axis=(-2, -1)).astype(float)
                 for frame in self.frames[-1:-3:-1]]
        scores = grid.np.exp(intercept + grid.np.sqrt(coverage[..., None])*growth_weight
                             + rank[..., None]*rank_weight + persistence[..., None]*prior_weight
                             + grid.np.sqrt(local[0][..., None])*latest
                             + grid.np.sqrt(local[1][..., None])*previous)
        probabilities = scores / scores.sum(axis=-1, keepdims=True)
        wet = grid.np.asarray(now["wet_probability"])
        self.assertEqual(result["model"], "regional_phase59_smooth")
        from scipy.ndimage import gaussian_filter
        expected = gaussian_filter(1-probabilities[..., 0], 1, mode="mirror", radius=12)
        grid.np.testing.assert_allclose(wet, expected, atol=1e-12, rtol=0)
        shares = probabilities[..., 1:] / probabilities[..., 1:].sum(axis=-1, keepdims=True)
        grid.np.testing.assert_allclose(now["wet_shares"], shares, atol=1e-12, rtol=0)
        self.assertGreater(grid.np.max(abs(wet - (1-probabilities[..., 0]))), .001)
        ref = champion.predict(champion.load_model(), grid.live.radar_values(self.frames, {"coast":grid.live.COAST})["coast"][0])
        q = lead15["wet_probability"][xy[0]][xy[1]]
        actual = [1-q] + [q*s for s in lead15["wet_shares"]]
        grid.np.testing.assert_allclose(actual, ref["probabilities"], atol=1e-14)
        archive = json.loads((grid.ROOT/"research/32-maximum/model.json").read_bytes())
        for h, lead in [(30, lead30), (60, lead60)]:
            field = grid.live.features(self.frames, ((10+h)//5,))["combined"][0]
            v = grid.live.compare.study.prior.growth_probability(float(field[xy[0]+2, xy[1]+2]),archive["growth_coefficients"][str(h)])
            self.assertAlmostEqual(lead["wet_probability"][xy[0]][xy[1]], v)
            self.assertEqual(lead["target_time"], int(self.slot.timestamp())+h*60)
            self.assertTrue(lead["experimental"])
            self.assertAlmostEqual(sum(lead["wet_shares"]),1)

    def test_strength_changes_both_occurrence_and_intensity_at_equal_coverage(self):
        wet, shares = grid.nowcast.predict(grid.np.array([.9998476]*3),
                                           grid.np.array([1., 5.4152393, 11.]),
                                           grid.np.array([.99996245]*3),
                                           grid.np.full(3, 5.), grid.np.full(3, 5.))
        self.assertTrue(wet[0] < wet[1] < wet[2])
        self.assertGreater(wet[1], .8)
        self.assertGreater(wet[2], .99)
        self.assertTrue(shares[0,3] < shares[1,3] < shares[2,3])
        grid.np.testing.assert_allclose(shares.sum(axis=1), 1)

    def test_observed_echoes_change_a_weak_projection_continuously(self):
        observed = grid.np.array([0., 1., 20/9, 3., 5.])
        growth, rank, prior = [grid.np.full_like(observed, v) for v in (.115, .367, .287)]
        wet, shares = grid.nowcast.predict(growth, rank, prior, observed, observed)
        self.assertTrue((grid.np.diff(wet) > 0).all())
        self.assertGreater(wet[2], wet[0])
        grid.np.testing.assert_allclose(shares.sum(axis=1), 1)

    def test_clear_sky_and_invalid_features(self):
        frames = [(grid.np.zeros_like(m), grid.np.zeros_like(r)) for m,r in self.frames]
        now = grid.build_grid(self.slot, frames)["leads"][0]
        self.assertLess(grid.np.max(now["wet_probability"]), .01)
        with self.assertRaises(ValueError):
            grid.nowcast.predict(1., grid.np.nan, 1., 0., 0.)

    def test_failed_acquisition_keeps_previous_grid(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"grid.json"
            grid.write_snapshot(path, {"issue_time":1})
            with patch.object(grid.live,"load_frame",side_effect=grid.live.RadarUnavailable("missing")):
                with self.assertRaises(grid.live.RadarUnavailable):
                    grid.refresh(path)
            self.assertEqual(json.loads(path.read_bytes()), {"issue_time":1})

    def test_cache_outage_preserves_previous_snapshot(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "grid.json"
            prior = {"issue_time": 1}
            grid.write_snapshot(path, prior)
            with self.assertRaises(grid.live.RadarUnavailable):
                grid.refresh(path, root / "empty-cache")
            self.assertEqual(json.loads(path.read_bytes()), prior)

    def test_cached_grid_reproduces_every_cell_and_recovers_after_interrupted_publication(self):
        issue = int(self.slot.timestamp())
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            store = grid.SourceStore(root / "cache")
            path = root / "grid.json"
            schedule = grid.live.frame_schedule(self.slot)
            for stamp, url in schedule:
                filename = Path(url).name.removeprefix("IMSRadar4GIS_").replace("_0.png", ".png")
                body = (grid.ROOT / "research/32-maximum/backfill-cache" / filename).read_bytes()
                store.tile("radar", "ims", int(stamp.timestamp()), body, received=issue)
            # A revision arriving after issue must not affect either the manifest or output.
            last, _ = schedule[-1]
            store.tile("radar", "ims", int(last.timestamp()), b"late invalid revision", received=issue+1)
            class Clock(datetime):
                @classmethod
                def now(cls, tz):
                    return self.slot + timedelta(seconds=7)
            with patch.object(grid, "datetime", Clock), patch.object(grid, "time") as clock:
                clock.time.return_value = issue + 7
                self.assertEqual(grid.refresh(path, store.root), issue)
                result = json.loads(path.read_bytes())
                direct = grid.build_grid(self.slot, self.frames)
                self.assertEqual({k: result[k] for k in direct}, direct)
                self.assertEqual(result["published_at"], issue + 7)
                self.assertEqual(result["inputs"]["as_of"], issue)
                self.assertEqual(len(result["inputs"]["radar"]), 4)
                path.unlink()
                self.assertEqual(grid.refresh(path, store.root), issue)
                self.assertEqual(json.loads(path.read_bytes()), result)


if __name__=="__main__":
    unittest.main()
