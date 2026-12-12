"""Use nearby gauge minutes only during training, then score exact-minute forecasts."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "21-long"))
import path

g = path.g


def design(rows):
    x = np.array([r["growth"] for r in rows])
    return np.column_stack((np.ones(len(x)), x, np.maximum(x-.25, 0)))


def train(rows, obs, radius):
    x = design(rows)
    labels, weights = [], []
    for r in rows:
        t = g.issue_time(r["scan"])+15*g.MINUTE
        neighborhood = [obs.get(t+i*g.MINUTE) for i in range(-radius,radius+1)]
        if None in neighborhood:
            labels.append(0)
            weights.append(0)
        else:
            labels.append(np.mean(np.asarray(neighborhood)>0))
            weights.append(r["w"])
    y = np.asarray(labels)
    w = np.array(weights, float) / sum(weights)
    def loss(beta):
        p = expit(x@beta)
        penalty = .000005*np.square(beta[1:]).sum()
        return w@np.square(p-y)+penalty, x.T@(2*w*(p-y)*p*(1-p))+.00001*np.r_[0,beta[1:]]
    fit = minimize(loss, [-5,8,0], jac=True, method="L-BFGS-B", options=dict(gtol=1e-10, ftol=1e-15))
    if not fit.success:
        raise ValueError(fit.message)
    return fit.x.tolist()


def main():
    obs = g.load_minutes(HERE.parent/"07-point/cache/gauge")
    def load(split):
        return path.load(split,15,obs)[0]
    old, new = load("train_old"),load("train")
    radii = [0,1,2,4]
    dev = {i:g.brier(new,expit(design(new)@train(old,obs,i))) for i in radii}
    winner = min(radii,key=dev.__getitem__)
    lock = dict(selected=winner, development=dev, coef=train(old+new,obs,winner), control=train(old+new,obs,0))
    dest = HERE/"adjacent-lock.json"
    raw = json.dumps(lock, indent=2)+"\n"
    if dest.exists() and dest.read_text()!=raw:
        raise ValueError("Frozen training changed")
    dest.write_text(raw)
    matched = [r for r in old if all(g.issue_time(r["scan"])+(15+i)*g.MINUTE in obs for i in range(-4,5))]
    sensitivity = {i:g.brier(new,expit(design(new)@train(matched,obs,i))) for i in radii}
    (HERE/"matched-development.json").write_text(json.dumps(dict(n=len(matched),dev=sensitivity),indent=2)+"\n")
    panels = {}
    for split in ("selection","february","november"):
        rows=load(split)
        preds=dict(growth=g.base(rows,"finalist"), live=g.base(rows,"reference"), challenger=expit(design(rows)@lock["coef"]),
                   exact_control=expit(design(rows)@lock["control"]))
        panels[split]=g.evaluate(rows,preds,np.ones(len(rows),bool),obs)
    (HERE/"adjacent-scores.json").write_text(json.dumps(panels, indent=2, allow_nan=False)+"\n")

if __name__=="__main__":
    main()
