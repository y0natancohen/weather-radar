"""Fit and score point-probability corrections conditional on radar projection disagreement."""
import csv
from datetime import date
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"16-forward"))
import mixture

G = mixture.G
ARMS = ("baseline", "blend_live", "magnitude", "direction", "confidence")


def inputs(rows):
    raw = np.array([[r[k] for k in ("growth","live","lag5")] for r in rows])
    growth, live, lag = raw.T
    spatial = growth-live
    temporal = growth-lag
    spread = np.ptp(raw, axis=1)
    base = G.base(rows,"finalist")
    reference = G.base(rows,"reference")
    # Square roots keep moderate disagreements informative on a mostly empty radar field.
    signed = lambda a: np.sign(a)*np.sqrt(abs(a))
    magnitude = np.sqrt(spread)
    features = {
        "magnitude":magnitude[:,None],
        "direction":np.column_stack((signed(spatial),signed(temporal))),
        "confidence":np.column_stack((magnitude,magnitude*base,signed(temporal))),
        "blend_live":((reference-base)*magnitude)[:,None],
        "baseline":np.zeros((len(rows),1)),
    }
    return base, reference, features


def fit(name, x, base, y):
    if name=="baseline":
        return [0.]
    if name=="blend_live":
        v=x[:,0]
        return [float(np.clip((v@(y-base))/(v@v),0,1)) if v@v else 0.]
    prior=logit(base)
    def objective(b):
        p=expit(prior+x@b)
        residual=p-y
        return np.mean(residual**2)+.0001*(b@b), (2/len(y))*(x.T@(residual*p*(1-p)))+.0002*b
    opt=minimize(objective,np.zeros(x.shape[1]),method="L-BFGS-B",jac=True,
                 bounds=[(-3,3)]*x.shape[1],options={"ftol":1e-15,"gtol":1e-9})
    if not opt.success:
        raise RuntimeError(opt.message)
    return opt.x.tolist()


def predict(name,x,base,b):
    if name in ("baseline","blend_live"):
        return base+x@b
    return expit(logit(base)+x@b)


def freeze(rows):
    days=np.array([((G.issue_time(r["scan"])+15*G.MINUTE).astimezone(G.ZONE).date()-date(2025,1,5)).days for r in rows])
    y=np.array([r["y"] for r in rows])
    base,_,features=inputs(rows)
    cv={}
    for name in ARMS:
        x=features[name]
        oof=np.full(len(rows),np.nan)
        per_fold=[]
        for start in range(0,56,14):
            train=(days<start-1)|(days>=start+15)
            val=(days>=start)&(days<start+14)
            b=fit(name,x[train],base[train],y[train])
            oof[val]=predict(name,x[val],base[val],b)
            per_fold.append(float(np.mean((oof[val]-y[val])**2)))
        if not np.isfinite(oof).all():
            raise ValueError("Missing winter validation prediction")
        cv[name]=dict(brier=float(np.mean((oof-y)**2)),folds=per_fold)
    winner=min(cv,key=lambda name:cv[name]["brier"])
    return dict(family=winner,coefficients=fit(winner,features[winner],base,y),winter_cv=cv,
                n=len(y),wet=int(y.sum()),sha256_winter=sha256((HERE.parent/"15-census/predictions.csv.gz").read_bytes()).hexdigest(),
                horizon=15,radar_age=10,fold_days=14,embargo_days=1)


def evaluate(rows,obs,lock):
    p,live,x=inputs(rows)
    q=predict(lock["family"],x[lock["family"]],p,lock["coefficients"])
    return G.evaluate(rows,dict(growth=p,live=live,challenger=q),np.ones(len(rows),bool),obs)


def run():
    winter=G.load_minutes(cache=HERE.parent/"13-winter/cache/gauge")
    lock=freeze(mixture.winter_rows(15,winter))
    path=HERE/"dense-lock.json"
    if path.exists() and json.loads(path.read_text())!=lock:
        raise ValueError("Different frozen fit")
    path.write_text(json.dumps(lock,indent=2)+"\n")
    rows=[r for r in G.load("selection") if r["horizon"]==15]
    obs=G.load_minutes(HERE.parent/"07-point/cache/gauge")
    selection=evaluate(rows,obs,lock)
    output=dict(selection=selection)
    if selection["gain_vs_growth"]["brier_gain"]>1e-15:
        directory=HERE.parent/"16-forward"
        obs=G.load_minutes(cache=directory/"cache/gauge")
        with gzip.open(directory/"predictions.csv.gz","rt") as stream:
            records=[r for r in csv.DictReader(stream) if r["supported"]=="1" and r["eligible15"]=="1" and r["y15"]!=""]
        output["forward"]={}
        strata=[]
        for period in ("january","march"):
            rows=[dict(scan=r["scan"],horizon=15,w=1,y=int(r["y15"]),growth=float(r["growth15"]),
                       live=float(r["live15"]),lag5=float(r["lag15"])) for r in records if r["period"]==period]
            output["forward"][period]=evaluate(rows,obs,lock)
            growth,live,x=inputs(rows)
            q=predict(lock["family"],x[lock["family"]],growth,lock["coefficients"])
            y=np.array([r["y"] for r in rows])
            days=[(G.issue_time(r["scan"])+15*G.MINUTE).astimezone(G.ZONE).date() for r in rows]
            start,duration=(date(2026,1,19),13) if period=="january" else (date(2026,3,1),15)
            sums=np.column_stack((np.ones(len(y)),(growth-y)**2,(live-y)**2,(q-y)**2))
            blocks=np.zeros(((duration+1)//2,4))
            np.add.at(blocks,[(d-start).days//2 for d in days],sums)
            strata.append(blocks)
        totals=sum(s.sum(axis=0) for s in strata)
        gains=G.gain_intervals(strata)
        output["forward_pooled"]=dict(n=int(totals[0]),scores={key:dict(brier=float(total/totals[0])) for
            key,total in zip(("growth","live","challenger"),totals[1:],strict=True)},
            gain_vs_growth=gains["reference"],gain_vs_live=gains["climatology"])
    (HERE/"dense-scores.json").write_text(json.dumps(output,indent=2,allow_nan=False)+"\n")
    print(lock)
    print({k:selection[k] for k in ("scores","gain_vs_growth","gain_vs_live")})


if __name__=="__main__":
    run()
