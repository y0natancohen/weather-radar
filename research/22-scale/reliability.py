"""Audit how the winter fit changes wet and dry forecasts by probability band."""
import json
from datetime import date
import numpy as np
from recalibrate import HERE, read, predict


def run():
    model=json.loads((HERE/"calibration-lock.json").read_text())
    parts=[read(k) for k in ("january","february","march")]
    d,y,_,p,_=[np.concatenate(v) for v in zip(*parts,strict=True)]
    q=predict(p,model["family"],model["coefficients"])
    loss=(p-y)**2-(q-y)**2
    def summary(use):
        return dict(n=int(use.sum()),wet=int(y[use].sum()),observed=float(y[use].mean()),path=float(p[use].mean()),
                    calibrated=float(q[use].mean()),brier_gain_sum=float(loss[use].sum()),wet_gain_sum=float((loss[use]*y[use]).sum()))
    bands={}
    for lo,hi in ((0,.01),(.01,.05),(.05,.2),(.2,1)):
        use=(p>=lo)&(p<hi)
        if use.any():bands[f"{lo:g}-{hi:g}"]=summary(use)
    days={str(date.fromordinal(int(k))):summary(d==k) for k in sorted(set(d))}
    without={k:1-((q[d!=v]-y[d!=v])**2).sum()/((p[d!=v]-y[d!=v])**2).sum() for k,v in zip(days,sorted(set(d)),strict=True)}
    (HERE/"reliability.json").write_text(json.dumps(dict(bands=bands,days=days,leave_day_out=without),indent=2,allow_nan=False)+"\n")

if __name__=="__main__":run()
