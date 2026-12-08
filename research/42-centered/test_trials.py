import unittest
import numpy as np
from trials import labels


class CenteredGaugeTest(unittest.TestCase):
    def test_all_five_classes_including_wet_neighbors(self):
        mm = np.array([[0,0,0,0,0], [.1,0,0,0,0], [.1,0,0,.1,0],
                       [.1,0,0,.2,0], [.1,.1,.1,.1,.3]]).ravel()
        np.testing.assert_array_equal(labels(mm,np.arange(2,25,5)),np.arange(5))

    def test_missing_neighbor_is_unknown(self):
        self.assertEqual(labels(np.array([0,.1,0,0,np.nan]),np.array([2]))[0],-1)
