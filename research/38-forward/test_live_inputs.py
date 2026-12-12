import unittest
from datetime import UTC, datetime, timedelta
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch

import numpy as np

import live_inputs as live


class LiveInputsTest(unittest.TestCase):
    def test_four_frames_ending_ten_minutes_before_slot(self):
        slot = datetime(2026,12,8,10,5,tzinfo=UTC)
        schedule = live.frame_schedule(slot)
        self.assertEqual([int((slot-s).total_seconds()/60) for s,_ in schedule],[25,20,15,10])
        self.assertTrue(schedule[-1][1].endswith("202612081155_0.png"))
        with self.assertRaises(ValueError):
            live.frame_schedule(slot+timedelta(seconds=1))

    def test_missing_gauge_uses_frozen_missing_branch(self):
        slot = datetime(2026,12,8,10,5,tzinfo=UTC)
        with TemporaryDirectory() as folder:
            location = Path(folder)/"location.json"
            location.write_text('{"latitude":32.08,"longitude":34.78}')
            with patch.object(live,"load_frame",return_value=((np.zeros((8,8)),None),{})):
                result = live.predict(slot,[0.,0.,0.,1.],location_file=location)
                for site in result["sites"].values():
                    self.assertTrue(site["active"])
                    np.testing.assert_allclose(site["champion"],site["challenger"],rtol=1e-14)
                    self.assertAlmostEqual(sum(site["champion"]),1.)
                self.assertEqual(len(result["radar"]),4)

    def test_wet_quartet_matches_archived_inputs(self):
        final = datetime(2024,2,5,18,40)
        folder = live.HERE.parent/"32-maximum/backfill-cache"
        files = [folder/((final-timedelta(minutes=k)).strftime("%Y%m%d%H%M")+".png") for k in (15,10,5,0)]
        if not all(p.is_file() for p in files):
            self.skipTest("Local archived quartet is unavailable")
        features = live.radar_values([live.image_fields(p) for p in files],{"coast":live.COAST})
        np.testing.assert_allclose(features["coast"],[.278385103,.165834755,.523092151],atol=2e-6)


if __name__ == "__main__":
    unittest.main()
