import unittest
import numpy as np
from trials import labels
from rain_target import observed


class CenteredGaugeTest(unittest.TestCase):
    def test_all_five_classes_including_wet_neighbors(self):
        mm = np.array([[0,0,0,0,0], [.1,0,0,0,0], [.1,0,0,.1,0],
                       [.1,0,0,.2,0], [.1,.1,.1,.1,.3]]).ravel()
        np.testing.assert_array_equal(labels(mm,np.arange(2,25,5)),np.arange(5))

    def test_missing_neighbor_is_unknown(self):
        self.assertEqual(labels(np.array([0,.1,0,0,np.nan]),np.array([2]))[0],-1)


    def test_point_and_array_labels_agree_at_both_edges(self):
        for minute in range(7):
            mm = np.zeros(7)
            mm[minute] = .1
            expected = int(1 <= minute <= 5)
            self.assertEqual(observed(dict(enumerate(mm)), 3), expected)
            self.assertEqual(labels(mm, np.array([3]))[0], expected)

    def test_invalid_values_cannot_count_as_dry(self):
        for v in (-.1, np.inf, np.nan):
            mm = np.array([0,0,.1,0,v])
            self.assertEqual(labels(mm,np.array([2]))[0], -1)
            with self.assertRaises(ValueError):
                observed(dict(enumerate(mm)), 2)
