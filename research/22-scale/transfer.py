"""Test the frozen winter calibrations on weighted fixed and autumn forecasts."""
import json
import numpy as np
from recalibrate import HERE, trajectory, predict

g=trajectory.g


def main():
    base_lock=json.loads((trajectory.HERE/"path-lock.json").read_text())["60"]
    obs=g.load_minutes(trajectory.POINT/"cache/gauge")
    out={}
    for split in ("selection","november"):
        rows,x=trajectory.load(split,60,obs)
        p=trajectory.forecast(rows,60,x[base_lock["winner"]],base_lock["coef"])
        out[split]={}
        for name in ("calibration","dual"):
            model=json.loads((HERE/f"{name}-lock.json").read_text())
            q=predict(p,model["family"],model["coefficients"])
            scores=g.evaluate(rows,dict(growth=g.base(rows,"finalist"),live=g.base(rows,"reference"),challenger=q),np.ones(len(q),bool),obs)
            paired=g.evaluate(rows,dict(growth=p,live=g.base(rows,"reference"),challenger=q),np.ones(len(q),bool),obs)
            scores["gain_vs_path"]=paired["gain_vs_growth"]
            out[split][name]=scores
    (HERE/"calibration-transfer.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")

if __name__=="__main__":main()
