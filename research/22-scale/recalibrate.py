"""Recalibrate the frozen one-hour path model on the full 2025 winter issue grid."""
import csv
import gzip
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

HERE = Path(__file__).resolve().parent
PREV = HERE.parent / "21-long"
sys.path.insert(0, str(PREV))
import path as trajectory

G = trajectory.g
LEADS = (10, 15, 20, 25, 35, 40, 65, 70)
FAMILIES = ("unchanged", "offset", "slope_and_offset")


def read(period):
    with gzip.open(PREV / f"{period}-raw.csv.gz", "rt") as stream:
        rows = [r for r in csv.DictReader(stream) if r["horizon"] == "60" and r.get("supported", "1") == "1" and r["y"] != ""]
    y = np.array([int(r["y"]) for r in rows])
    t = [(G.issue_time(r["scan"]) + 60 * G.MINUTE).astimezone(G.ZONE) for r in rows]
    day = np.array([v.date().toordinal() for v in t])
    if len(set(t)) != len(rows):
        raise ValueError("Duplicate forecast target")
    x = np.array([max(float(r[f"live{i}"]) for i in LEADS[:-1]) - float(r["live70"]) for r in rows])
    lock = json.loads((PREV / "path-lock.json").read_text())["60"]
    assert lock["winner"] == "path_peak"
    live = G.base(rows, "reference")
    path = expit(logit(live) + x * lock["coef"][0])
    return day, y, live, path, G.base(rows, "finalist")


def features(p, family):
    offset = np.ones(len(p))
    if family == "unchanged":
        return np.zeros((len(p), 1))
    if family == "offset":
        return offset[:, None]
    return np.column_stack((offset, logit(p) - logit(0.1)))


def fit(p, y, family):
    x = features(p, family)
    def loss(b):
        q = expit(logit(p) + x @ b)
        return np.mean((q-y)**2) + 0.0001*(b@b), x.T@(2*(q-y)*q*(1-q))/len(q) + 0.0002*b
    bounds = [(-2,2)] if x.shape[1] == 1 else [(-2,2),(-0.8,2)]
    result = minimize(loss, np.zeros(x.shape[1]), jac=True, bounds=bounds, method="L-BFGS-B", options={"gtol":1e-10,"ftol":1e-14})
    if not result.success:
        raise ValueError(result.message)
    return result.x.tolist()


def predict(p, family, b):
    return expit(logit(p) + features(p, family) @ b)


def score(parts, model, predictor=predict):
    grouped = {2: [], 7: []}
    pieces = []
    for d, y, live, p, growth in parts:
        q = predictor(p, model["family"], model["coefficients"])
        values = np.column_stack((live, p, q, growth))
        pieces.append((d,y,values))
        for width in grouped:
            groups = (d-d.min())//width
            b = np.zeros((groups.max()+1, 5))
            np.add.at(b, groups, np.column_stack((np.ones(len(d)),(values-y[:,None])**2)))
            grouped[width].append(b)
    y = np.concatenate([v[1] for v in pieces])
    d = np.concatenate([v[0] for v in pieces])
    values = np.vstack([v[2] for v in pieces])
    if len(np.unique(d)) != sum(len(np.unique(v[0])) for v in pieces):
        raise ValueError("Overlapping calendar partitions")
    result = dict(n=len(y), wet=int(y.sum()), wet_dates=len(set(d[y==1])), scores={})
    for name, p in zip(("live","path","calibrated","growth"),values.T,strict=True):
        loss=(p-y)**2
        result["scores"][name]=dict(brier=float(loss.mean()),nll=float(-np.log(np.where(y,p,1-p)).mean()),mean=float(p.mean()),wet=float((loss*y).mean()),dry=float((loss*(1-y)).mean()))
    for width, blocks in grouped.items():
        result[str(width)]={name:G.gain_intervals([b[:,[0,idx,idx,3]] for b in blocks])["reference"] for name,idx in (("live",1),("path",2),("growth",4))}
    return result


def main():
    d,y,_,p,_ = read("winter")
    days = d-date(2025,1,5).toordinal()
    cv = {}
    for family in FAMILIES:
        q=np.full(len(y),np.nan)
        for start in range(0,56,14):
            train=(days<start-1)|(days>=start+15)
            val=(start<=days)&(days<start+14)
            q[val]=predict(p[val],family,fit(p[train],y[train],family))
        if not np.isfinite(q).all():
            raise ValueError("Incomplete development folds")
        cv[family]=float(np.mean((q-y)**2))
    family=min(cv,key=cv.__getitem__)
    model=dict(family=family,coefficients=fit(p,y,family),cv=cv)
    lock=HERE/"calibration-lock.json"
    if lock.exists() and json.loads(lock.read_text())!=model:
        raise ValueError("Frozen fit changed")
    lock.write_text(json.dumps(model,indent=2)+"\n")
    parts={name:read(name) for name in ("january","february","march")}
    scores={name:score([v],model) for name,v in parts.items()}
    scores["pooled"]=score(list(parts.values()),model)
    (HERE/"calibration.json").write_text(json.dumps(scores,indent=2,allow_nan=False)+"\n")

if __name__=="__main__":
    main()
