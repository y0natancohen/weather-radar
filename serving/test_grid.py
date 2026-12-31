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
import predictor
import source_health


class GridTest(unittest.TestCase):
    def setUp(self):
        self.slot = datetime(2024,2,5,16,50,tzinfo=timezone.utc)
        folder = grid.ROOT/"research/32-maximum/backfill-cache"
        paths = [folder / Path(p).name.removeprefix("IMSRadar4GIS_").replace("_0.png",".png")
                 for _,p in grid.live.frame_schedule(self.slot)]
        self.frames = [grid.live.image_fields(path) for path in paths]

    def test_quarter_spatial_fit_on_archived_frames(self):
        config = dict(predictor.CONFIG, predictor=predictor.QUARTER, model=predictor.QUARTER_MODEL)
        result = grid.build_grid(self.slot, self.frames, config=config)
        fields = grid.live.features(self.frames, (2, 5, 8, 14))
        _, context, _ = grid.regional._design(self.frames, fields)
        x, y = predictor.station_cell(result["grid"])
        expected = grid.quarter.predict(context, x, y)
        grid.np.testing.assert_allclose(result["station_rate"], expected, rtol=0, atol=1e-10)
        with patch.dict(grid.CONFIG, predictor="station_grid_v7"), self.assertRaisesRegex(ValueError, "another revision"):
            grid.check_revision(result)
        with patch.dict(grid.CONFIG, config):
            grid.check_revision(result)
            del result["station_rate"]
            with self.assertRaisesRegex(ValueError, "another revision"):
                grid.check_revision(result)

    def test_quarter_probabilities_on_identical_features(self):
        # Radar projections differ across architectures. Freeze the station inputs
        # from the same archived scans to isolate the fitted intensity model.
        np = grid.np
        with np.load(Path(__file__).parent / "fixtures/quarter.npz") as data:
            # Distinct coordinates expose axis swaps and incorrect crop margins.
            x, y = 28, 35
            point = np.full((4, 3, 66, 66), np.nan)
            point[:, :, y+2, x+2] = data["point"]
            local = np.full((62, 62, 2), np.nan)
            local[y, x] = data["local"]
            areas = {h: np.full((62, 62, 3), np.nan) for h in (15, 30, 60)}
            tracks = np.full((3, 62, 62, 8), np.nan)
            for j, h in enumerate(areas):
                areas[h][y, x] = data["areas"][j]
            tracks[:, y, x] = data["tracks"]
            images = np.full((3, 82, 82, 15), 255, dtype=np.uint8)
            images[:, y-2:y+23, x-2:x+23] = data["patch"]
            actual = grid.quarter.predict((point, local, areas, tracks, images), x, y)
        grid.np.testing.assert_allclose(actual, [
            [0.34020911811608884, 0.3795515000505737, 0.25445744993304076, 0.025781931900296647],
            [0.4465251637002628, 0.3722575553359111, 0.16789413180862797, 0.013323149155198222],
        ], rtol=0, atol=1e-10)

    def test_wet_snapshot_uses_each_projection_and_calibration(self):
        issue = int(self.slot.timestamp())
        with patch.object(grid.time, "time", return_value=issue + 7):
            result = grid.build_grid(self.slot, self.frames)
        self.assertEqual(result["generated_at"], issue + 7)
        self.assertEqual(result["issue_time"], issue)
        predictor.check_grid(dict(result, published_at=issue+8), predictor.CONFIG["grid"])
        geometry = result["grid"]
        self.assertEqual((geometry["width"], geometry["height"]), (62, 62))
        now, lead15, lead30, lead60 = result["leads"]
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
        self.assertEqual(result["model"], "regional_transitions_v3")
        from scipy.ndimage import gaussian_filter
        expected = gaussian_filter(1-probabilities[..., 0], 1, mode="mirror", radius=12)
        grid.np.testing.assert_allclose(wet, expected, atol=1e-12, rtol=0)
        shares = probabilities[..., 1:] / probabilities[..., 1:].sum(axis=-1, keepdims=True)
        grid.np.testing.assert_allclose(now["wet_shares"], shares, atol=1e-12, rtol=0)
        self.assertGreater(grid.np.max(abs(wet - (1-probabilities[..., 0]))), .001)
        from scipy.special import softmax
        features = grid.regional.design(self.frames, grid.live.features(self.frames, (2, 5, 8, 14)))
        fit = json.loads((grid.ROOT/"serving/regional.json").read_bytes())
        future, base = grid.regional.predict_with_base(self.frames, grid.live.features(self.frames, (2,5,8,14)))
        x, y = predictor.station_cell(result["grid"])
        self.assertEqual(result["station_radar_30"], base[30][0][y,x])
        grid.check_revision(result)
        with self.assertRaisesRegex(ValueError, "another revision"):
            grid.check_revision({k: v for k, v in result.items() if k != "coast_motion"})
        _, _, motion, _ = grid.regional.predict_grid(
            self.frames, grid.live.features(self.frames, (2, 5, 8, 14)), leads=(15, 30, 60)
        )
        self.assertEqual(result["coast_motion"], [motion[str(h)][y][x] for h in (15, 30, 60)])
        self.assertEqual(set(result["motion"]), set(map(str, predictor.INTERMEDIATE)))
        for h, lead in [(15, lead15), (30, lead30), (60, lead60)]:
            expected = softmax(features[h] @ fit["coefficients"][str(h)], axis=-1)
            q = grid.np.array(lead["wet_probability"])
            shares = grid.np.array(lead["wet_shares"])
            self.assertEqual(q.shape, (62, 62))
            self.assertEqual(shares.shape, (62, 62, 4))
            grid.np.testing.assert_array_equal(q, future[h][0])
            grid.np.testing.assert_allclose(1-base[h][0], expected[..., 0], atol=1e-14)
            grid.np.testing.assert_allclose(base[h][0][..., None]*shares, expected[..., 1:], atol=1e-14)
            grid.np.testing.assert_allclose(q[..., None]*shares, q[..., None]*base[h][1], atol=1e-14)
            self.assertEqual(lead["minutes"], h)
            self.assertEqual(lead["target_time"], int(self.slot.timestamp())+h*60)
            self.assertEqual(lead["experimental"], h != 15)
            grid.np.testing.assert_allclose(shares.sum(axis=-1), 1)

    def test_same_timestamp_cannot_relabel_an_older_model(self):
        slot = self.slot
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"grid.json"
            previous = {"issue_time": int(slot.timestamp()), "model": "regional_phase59_smooth"}
            grid.write_snapshot(path, previous)
            with patch.object(grid, "datetime") as clock:
                clock.now.return_value = slot
                with self.assertRaisesRegex(ValueError, "^Grid already issued by another revision$"):
                    grid.refresh(path)
                self.assertEqual(json.loads(path.read_bytes()), previous)
                path.unlink()
                store = grid.SourceStore(path.parent / "cache")
                store.save_issue("grid", int(slot.timestamp()), previous)
                with self.assertRaisesRegex(ValueError, "another revision"):
                    grid.refresh(path, store.root)
                self.assertFalse(path.exists())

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
            with patch.object(grid.ims, "download", side_effect=TimeoutError()):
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
                self.assertEqual(result["inputs"]["feature_version"], "regional-grid-coast84")
                self.assertEqual(store.get_issue("grid", issue), result)
                with source_health.readonly(store.dbpath) as db:
                    health = source_health.window_report(db, issue, issue+8)["products"]["grid"]
                self.assertEqual(health["published_receipt_eligible"], 1)
                self.assertEqual(health["publication_lag_p50_seconds"], 7)
                self.assertEqual(health["unaccounted"], 0)
                path.unlink()
                with patch.object(grid.live, "cached_frames", side_effect=AssertionError("recomputed")):
                    self.assertEqual(grid.refresh(path, store.root), issue)
                self.assertEqual(json.loads(path.read_bytes()), result)


if __name__=="__main__":
    unittest.main()
