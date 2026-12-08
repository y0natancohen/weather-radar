import unittest
import numpy as np
from ground_truth import labels, peak_mm


class PeakTest(unittest.TestCase):
    def test_pulse_and_window_edges(self):
        mm = np.zeros(30)
        mm[15] = 1.1
        result = peak_mm(mm, np.arange(30))
        np.testing.assert_array_equal(np.flatnonzero(result>0), np.arange(10,20))
        self.assertTrue(np.isnan(result[:4]).all() and np.isnan(result[-5:]).all())

    def test_peak_bins_and_missing(self):
        mm = np.repeat([0,.1,.2,.3,.6,.7,np.nan],10)
        idx = np.arange(4,70,10)
        np.testing.assert_array_equal(labels(mm,idx), [0,1,2,3,3,4,-1])
        mm[39] = np.nan
        self.assertTrue(np.isnan(peak_mm(mm,[34])[0]))
