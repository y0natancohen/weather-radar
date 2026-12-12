import unittest
import numpy as np
from candidates import fit, predict


class Candidates(unittest.TestCase):
    def test_invariants(self):
        rng = np.random.default_rng(2)
        x = rng.random((150,7))
        x[:,6] = 0
        x[:10,6] = 1
        q = .05+.7*x[:,0]
        shares = np.array([.15,.30,.30,.25])
        y = rng.integers(5,size=len(x))
        w = np.where(y==0,4,1)
        m = fit(x,y,q,w,shares)
        forecasts = predict(m,x,q,shares)
        for name,p in forecasts.items():
            self.assertTrue(np.all(p>=0))
            np.testing.assert_allclose(p.sum(axis=1),1)
            if "occurrence" not in name:
                np.testing.assert_allclose(p[:,0],1-q)
            if "light_split" in name:
                np.testing.assert_allclose(p[:,3:],q[:,None]*shares[2:])
            if name.startswith("gauge"):
                np.testing.assert_allclose(p[:10,1:],q[:10,None]*shares)
        p = predict(fit(x,y*0,q,w,shares),x,q,shares)["radar_intensity"]
        np.testing.assert_allclose(p[:,1:],q[:,None]*shares)
