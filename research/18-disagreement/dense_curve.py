"""Test a shrunk monotone calibration curve on dense winter and a separate calendar."""
from datetime import date
import json
import gzip
import csv
from pathlib import Path
import numpy as np
from scipy.special import expit, logit
import dense

HERE=Path(__file__).resolve().parent
G=dense.G
EDGES=(0,.01,.05,.2,.4,.6,.8,1.)
PRIOR=(None,64,256,1024)


def fit(p,y,prior):
    if prior is None:
        return {"x":[],"prob":[]}
    knots=[]
    for lo,hi in zip(EDGES,EDGES[1:]):
        use=(p>=lo)&(p<hi)
        n=use.sum()
        if n:
            center=p[use].mean()
            knots.append((float(center),float((y[use].sum()+prior*center)/(n+prior)),n+prior))
    x,values,weight=map(np.array,zip(*knots,strict=True))
    from scipy.optimize import isotonic_regression
    curve=isotonic_regression(values,weights=weight).x
    return dict(x=x.tolist(),prob=curve.tolist())


def apply(p,model):
    if not model["x"]:
        return p
    x=logit(model["x"])
    return expit(logit(p)+np.interp(logit(p),x,logit(model["prob"])-x))


def main():
    obs=G.load_minutes(cache=HERE.parent/"13-winter/cache/gauge")
    rows=dense.mixture.winter_rows(15,obs)
    p=G.base(rows,"finalist")
    y=np.array([r["y"] for r in rows])
    days=np.array([((G.issue_time(r["scan"])+15*G.MINUTE).astimezone(G.ZONE).date()-date(2025,1,5)).days for r in rows])
    scores=[]
    for prior in PRIOR:
        fold=np.full(len(rows),np.nan)
        for a in range(0,56,14):
            use=(days<a-1)|(days>=a+15)
            test=(days>=a)&(days<a+14)
            fold[test]=apply(p[test],fit(p[use],y[use],prior))
        scores.append(float(np.mean((y-fold)**2)))
    prior=PRIOR[np.argmin(scores)]
    lock=dict(development_brier=scores,priors=PRIOR,prior=prior,curve=fit(p,y,prior))
    target=HERE/"curve-lock.json"
    encoded=json.dumps(lock,indent=2,allow_nan=False)+"\n"
    if target.exists() and target.read_text()!=encoded:
        raise ValueError("Dense curve lock changed")
    target.write_text(encoded)
    obs=G.load_minutes(HERE.parent/"07-point/cache/gauge")
    rows=[r for r in G.load("selection") if r["horizon"]==15]
    p=G.base(rows,"finalist")
    q=apply(p,lock["curve"])
    out=G.evaluate(rows,dict(growth=p,live=G.base(rows,"reference"),challenger=q),np.ones(len(q),bool),obs)
    (HERE/"curve-selection.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    external={}
    forward=HERE.parent/"16-forward"
    obs=G.load_minutes(cache=forward/"cache/gauge")
    with gzip.open(forward/"predictions.csv.gz","rt") as stream:
        available=[r for r in csv.DictReader(stream) if r["supported"]=="1" and r["eligible15"]=="1" and r["y15"]!=""]
    for period in ("january","march"):
        items=[r for r in available if r["period"]==period]
        rows=[dict(scan=r["scan"],horizon=15,w=1,y=int(r["y15"])) for r in items]
        p=np.array([float(r["p_growth15"]) for r in items])
        live=np.array([float(r["p_live15"]) for r in items])
        external[period]=G.evaluate(rows,dict(growth=p,live=live,challenger=apply(p,lock["curve"])),np.ones(len(p),bool),obs)
    (HERE/"curve-transfer.json").write_text(json.dumps(external,indent=2,allow_nan=False)+"\n")
    print(prior,scores,{k:v["gain_vs_growth"]["brier_skill"] for k,v in external.items()})

if __name__=="__main__":
    main()
