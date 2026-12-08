"""Fit a radar-to-gauge amount distribution on development and score rain occurrence."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, gammaln

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "14-dense"))
import storm

G = storm.g
ARMS = ("poisson", "negative_binomial", "negative_binomial_curve", "binary_curve")


def design(rows, arm):
    x = np.array([float(r["growth"]) for r in rows])
    cols = [np.ones(len(x)), x]
    if arm.endswith("curve"):
        cols.append(x*(1-x))
    return np.column_stack(cols)


def fit(rows, obs, arm):
    x = design(rows,arm)
    y = np.array([r["y"] for r in rows])
    amounts = np.array([obs[G.issue_time(r["scan"])+r["horizon"]*G.MINUTE] for r in rows])
    counts = np.rint(10 * amounts)
    if not np.allclose(10 * amounts,counts) or not np.array_equal(counts>0,y>0):
        raise ValueError("The measured minute amounts do not satisfy the count model")
    w = np.array([r["w"] for r in rows],float)
    w /= w.sum()
    nb = arm.startswith("negative_binomial")
    def objective(params):
        beta = params[:x.shape[1]]
        eta = x @ beta
        mu = np.exp(eta)
        if arm == "binary_curve":
            loss = np.logaddexp(0,eta) - y*eta
        elif nb:
            size = np.exp(params[-1])
            loss = (gammaln(size)-gammaln(size+counts) + size*np.log1p(mu/size)
                    + counts*(np.log(size+mu)-eta))
        else:
            loss = mu-counts*eta
        return w @ loss + .00002 * (beta[1:] @ beta[1:])
    start = [-4.,4.] + [0.]*(x.shape[1]-2) + ([0.] if nb else [])
    opt = minimize(objective,start,method="L-BFGS-B",bounds=[(-14,12)]*x.shape[1]+([(-5,5)] if nb else []),
                   options=dict(ftol=1e-13,gtol=1e-8))
    if not opt.success:
        raise RuntimeError(opt.message)
    return opt.x.tolist()


def predict(rows,arm,params):
    x = design(rows,arm)
    eta = x @ params[:x.shape[1]]
    if arm == "binary_curve":
        return expit(eta)
    mu = np.exp(eta)
    if arm == "poisson":
        return -np.expm1(-mu)
    size = np.exp(params[-1])
    return -np.expm1(-size*np.log1p(mu/size))


def main():
    obs = G.load_minutes(HERE.parent / "07-point/cache/gauge")
    old, recent = [G.load(k) for k in ("train_old","train")]
    get = lambda rows,h: [r for r in rows if r["horizon"]==h]
    dev = {}
    for arm in ARMS:
        params = fit(get(old,15),obs,arm)
        valid = get(recent,15)
        dev[arm] = G.brier(valid,predict(valid,arm,params))
    winner = min(dev,key=dev.__getitem__)
    params = {str(h):fit(get(old+recent,h),obs,winner) for h in G.LEADS}
    lock = dict(winner=winner, development=dev, development_growth=G.brier(valid,G.base(valid,"finalist")), params=params)
    dest=HERE/"count-lock.json"
    if dest.exists() and json.loads(dest.read_text()) != lock:
        raise ValueError("Count model lock differs")
    dest.write_text(json.dumps(lock,indent=2)+"\n")
    selection=G.load("selection")
    results={}
    for h in G.LEADS:
        rows=get(selection,h)
        preds=dict(growth=G.base(rows,"finalist"),live=G.base(rows,"reference"),
                   challenger=predict(rows,winner,params[str(h)]))
        results[h]=G.evaluate(rows,preds,np.ones(len(rows),bool),obs)
    (HERE/"count-selection.json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
