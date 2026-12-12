import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from frame_cache import complete, MAGIC, END
from run import TEST, labels, match, table, training_mask


class ArchiveEvaluationTests(unittest.TestCase):
    def test_measured_thresholds(self):
        for ticks, category in [(0,0),(1,1),(2,2),(3,3),(6,3),(7,4)]:
            a = np.array([0, 0, ticks, 0, 0])
            self.assertEqual(labels(a)[2], category)

    def test_neighbors_and_gaps(self):
        self.assertEqual(labels(np.array([1, 0, 0, 1, 0]))[2], 0)
        self.assertEqual(labels(np.array([0, 1, 1, 0, 0]))[2], 2)
        self.assertEqual(labels(np.array([0, -1, 1, 0, 0]))[2], -1)

    def test_test_periods_and_future_training_are_excluded(self):
        lo,hi = TEST['february']
        a = np.array([lo-5, lo-1, lo, hi, hi+10])
        mask = training_mask(a,a+2,hi+10)
        self.assertEqual(mask.tolist(), [True, False, False, True, False])

    def test_every_minute_has_one_forecast_at_each_lead(self):
        scans, targets, bins, _ = match(np.array([100,105]), np.array([0,2]),15,100,np.zeros(36))
        np.testing.assert_array_equal(targets,np.arange(125,135))
        np.testing.assert_array_equal(targets-scans, [25,26,27,28,29]*2)

    def test_prior_calibration_and_normalization(self):
        p = np.array([.9,.04,.025,.025,.01])
        result=table(np.zeros(10,dtype=int), np.arange(10)%5, p)
        np.testing.assert_allclose(result,np.repeat(p[None,:],6,axis=0))

    def test_html_and_truncated_caches_are_retried(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)/"example.png"
            for invalid in (b"<html>missing</html>", MAGIC + b"truncated body"):
                path.write_bytes(invalid)
                self.assertFalse(complete(path))
            path.write_bytes(MAGIC + b"framing test" + END)
            self.assertTrue(complete(path))
