import unittest

import numpy as np
from scipy.optimize import isotonic_regression

from learn import correct, distribution, losses


class OrdinalTest(unittest.TestCase):
    def test_cdf_projection(self):
        x = np.random.default_rng(46).normal(.5,.4,(50,4))
        expected = np.array([isotonic_regression(row).x.clip(0,1) for row in x])
        np.testing.assert_allclose(distribution(x).cumsum(1)[:,:4],expected,atol=1e-12)

    def test_fits_ignore_outcomes_after_split(self):
        r = np.random.default_rng(46)
        x = r.normal(size=(220,3))
        x[::7,0] = np.nan
        y = r.integers(0,5,len(x))
        fit = np.arange(len(x)) < 180
        ref = np.tile([.55,.2,.1,.1,.05],(len(x),1))
        for kind in ("linear","tree"):
            p = correct(x,y,ref,fit,~fit,kind)
            yy = np.where(fit,y,(y+1)%5)
            np.testing.assert_allclose(p,correct(x,yy,ref,fit,~fit,kind))
            self.assertTrue(np.isfinite(losses(p,y[~fit])).all())


class ComparisonTest(unittest.TestCase):
    def test_missing_input_keeps_original_operating_forecast(self):
        from evaluate import predict
        r = np.random.default_rng(46)
        n = 165
        ref = np.tile([.6,.1,.1,.1,.1], (n,1))
        index = np.arange(n)
        d = dict(X=r.normal(size=(n,2)), lead=np.full(n,15), y=r.integers(0,5,n),
                 active=index>=0, reference=ref)
        groups = {"core":[0],"local":[1]}
        available = {"core":index>=0,"local":index%2==0}
        p,ok,meta = predict(d,"1_transition",(["core","local"],["local"],"linear"),
                            groups,available,index<130,index>=130)
        self.assertTrue(meta["fitted"])
        np.testing.assert_array_equal(ref[~ok],p[~ok])
        self.assertFalse(np.array_equal(ref[ok&(index>=130)],p[ok&(index>=130)]))
