import unittest
import numpy as np
from compare import echo_scores, storm_ids, fit_offset
from scipy.special import softmax


class SpatialTests(unittest.TestCase):
    def test_future_echo_is_verification_only(self):
        feats={(100,15):(0,.75,0,0,0,0,0)}
        truth={100:0,125:1}
        scores=echo_scores(feats,truth,[100,115],15,90,200)
        self.assertEqual(scores["repeat"]["fn"],1)
        self.assertEqual(scores["advect"]["hit"],1)
        self.assertEqual(scores["advect"]["n"],1)

    def test_missing_minutes_separate_storms(self):
        vals=storm_ids(np.array([0,.1,0,.2,np.nan,.1,0]))
        self.assertEqual(vals[1],vals[3])
        self.assertNotEqual(vals[3],vals[5])

    def test_absent_echo_keeps_baseline_probability(self):
        p=np.full((10,5),.2)
        z=np.zeros((10,2))
        b=fit_offset(p,z,np.zeros(10,dtype=int))
        np.testing.assert_allclose(softmax(np.log(p)+z@b,axis=1),p)
