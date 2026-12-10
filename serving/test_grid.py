from datetime import datetime, timezone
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
        field = grid.live.features(self.frames, (2,))["combined"][0]
        expected = champion.predict(grid.horizon_models()[0], float(field[xy[0]+2, xy[1]+2]))
        self.assertAlmostEqual(now["wet_probability"][xy[0]][xy[1]], 1-expected["probabilities"][0])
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

    def test_failed_acquisition_keeps_previous_grid(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"grid.json"
            grid.write_snapshot(path, {"issue_time":1})
            with patch.object(grid.live,"load_frame",side_effect=grid.live.RadarUnavailable("missing")):
                with self.assertRaises(grid.live.RadarUnavailable):
                    grid.refresh(path)
            self.assertEqual(json.loads(path.read_bytes()), {"issue_time":1})


if __name__=="__main__":
    unittest.main()
