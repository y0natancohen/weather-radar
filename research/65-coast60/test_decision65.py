import json
import unittest

import decision65 as release
import numpy as np


class CoastDecisionTest(unittest.TestCase):
    def test_only_matched_coast_60_changes(self):
        root = release.HERE.parents[1]
        previous = json.loads(
            (root / "research/unified/thresholds-v2.json").read_bytes()
        )
        previous["coast"]["predictor"] = "station_grid_v3"
        previous["coast"]["thresholds"]["60"] = 0.3927509750748537
        self.assertEqual(previous, release.release())
        self.assertEqual(
            previous, json.loads((root / "research/unified/thresholds-v3.json").read_bytes())
        )

    def test_rejects_conflicting_readings_and_incomplete_labels(self):
        coast = release.load_archive(release.MOTION / "coast.json.gz")
        with np.load(release.REGIONAL / "lead60.npz") as data:
            archive = release.matches(coast, data)
            self.assertEqual(len(archive["issues"]), 569)
            t = archive["issues"][0][0]
            gauge = dict(archive["minutes"])
            gauge[t + 3600] += 1
            with self.assertRaisesRegex(ValueError, "Conflicting"):
                release.matches(dict(coast, minutes=list(gauge.items())), data)
            del gauge[t + 3600]
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                release.scores(dict(archive, minutes=list(gauge.items())), coast)

    def test_rejects_tie_with_motion(self):
        coast = release.load_archive(release.MOTION / "coast.json.gz")
        station = dict(coast["issues"])
        with np.load(release.REGIONAL / "lead60.npz") as data:
            archive = release.matches(coast, data)
        archive["issues"] = [[t, station[t]] for t, _ in archive["issues"]]
        with self.assertRaisesRegex(ValueError, "No improvement"):
            release.scores(archive, coast)
