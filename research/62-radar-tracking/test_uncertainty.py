import unittest

import numpy as np
from uncertainty import errors, region


class RegionTests(unittest.TestCase):
    def test_missing_tracks_fail_coverage_and_short_calibration_abstains(self):
        data = (
            [
                {"event": "a", "path": [[2, 1], [4, 1]]},
                {"event": "b", "path": [[2, 1], [6, 1]]},
                {"event": "c", "path": [[2, 1]]},
            ],
            np.array([[[5, 1]], [[np.nan, np.nan]], [[3, 1]]], float),
        )
        observed = errors(*data, 1)
        train = (np.array([3.0, 2.0, 1.0]), np.ones(3), 1)
        self.assertIsNone(region(train, {}, False, 0.9))
        result = region(train, {"later": observed}, False, 0.5)
        self.assertEqual(result["multiplier"], 2.0)
        self.assertEqual(result["results"]["later"]["valid"], 1)
        self.assertEqual(result["results"]["later"]["events"], 2)
        self.assertEqual(result["results"]["later"]["coverage"], 0.5)
