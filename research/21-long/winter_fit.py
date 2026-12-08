"""Fit the +30 edge correction on a complete winter clock before replay on later dates."""
import csv
from datetime import date
import gzip
from hashlib import sha256
import json
import numpy as np

from neighborhood import HERE,POINT,g,inputs,load

ARMS=("fresh","edge_nonnegative","edge_signed","center_state","prior_footprint")
FIELDS=("live","growth","lag5","spatial","max5","lag5_spatial")
ORIGIN=date(2025,1,5)


def read(path):
    with gzip.open(path,"rt") as stream:
        return [dict(scan=r["scan"],horizon=30,w=1,y=int(r["y"]),**{k:float(r[k]) for k in FIELDS})
                for r in csv.DictReader(stream) if r["horizon"]=="30" and r.get("supported","1")=="1" and r["y"]!=""]


def design(rows):
    p,v=inputs(rows)
    delta=v["edge"][:,0]
    center=np.array([r["growth"]>=.10 for r in rows])
    footprint=np.array([r["lag5_spatial"]>=.10 for r in rows])
    def partition(gate):
        return np.stack((delta*(~gate),delta*gate),axis=1)
    return p,dict(fresh=np.zeros((len(rows),1)),edge_nonnegative=delta[:,None],edge_signed=delta[:,None],
                  center_state=partition(center),prior_footprint=partition(footprint))


def fit(arm,p,x,y):
    low=0. if arm=="edge_nonnegative" else -1.
    return np.clip(x.T@(y-p)/((x*x).sum(axis=0)+1e-5*len(y)),low,1.).tolist()


def forecast(p,x,b):
    return np.clip(p+x@b,1e-6,1-1e-6)


def freeze(rows):
    days=np.array([((g.issue_time(r["scan"])+30*g.MINUTE).astimezone(g.ZONE).date()-ORIGIN).days for r in rows])
    if min(days)<0 or max(days)>55: raise ValueError("Outside winter training calendar")
    y=np.array([r["y"] for r in rows])
    p,variants=design(rows)
    cv={}
    for arm in ARMS:
        x=variants[arm]
        oof=np.full(len(rows),np.nan)
        folds=[]
        for start in range(0,56,14):
            train=(days<start-1)|(days>=start+15)
            val=(days>=start)&(days<start+14)
            beta=fit(arm,p[train],x[train],y[train])
            oof[val]=forecast(p[val],x[val],beta)
            folds.append(dict(n=int(val.sum()),wet=int(y[val].sum()),coef=beta,brier=float(np.mean((oof[val]-y[val])**2))))
        if not np.isfinite(oof).all(): raise ValueError("Incomplete cross-validation")
        cv[arm]=dict(brier=float(np.mean((oof-y)**2)),folds=folds)
    winner=min(cv,key=lambda k:cv[k]["brier"])
    return dict(winner=winner,coefficients=fit(winner,p,variants[winner],y),cv=cv,n=len(y),wet=int(y.sum()),
                two_week_folds=4,embargo_days=1,threshold=.10,ridge=1e-5,sha256=sha256((HERE/"winter-raw.csv.gz").read_bytes()).hexdigest())


def evaluate(rows,obs,lock):
    p,variants=design(rows)
    q=forecast(p,variants[lock["winner"]],lock["coefficients"])
    pred=dict(growth=p,live=g.base(rows,"reference"),challenger=q)
    return g.evaluate(rows,pred,np.ones(len(q),bool),obs)


def main():
    rows=read(HERE/"winter-raw.csv.gz")
    expected=g.load_minutes(cache=HERE.parent/"13-winter/cache/gauge")
    if not all(r["y"]==int(expected[g.issue_time(r["scan"])+30*g.MINUTE]>0) for r in rows):
        raise ValueError("Winter targets do not match gauge")
    lock=freeze(rows)
    dest=HERE/"winter-fit-lock.json"
    encoded=json.dumps(lock,indent=2,allow_nan=False)+"\n"
    if dest.exists() and dest.read_text()!=encoded: raise ValueError("Winter fit changed")
    dest.write_text(encoded)
    obs=g.load_minutes(POINT/"cache/gauge")
    tests={name:load(name,30,obs) for name in ("selection","february","november")}
    tests["dense_february"]=read(HERE/"february-raw.csv.gz")
    out={k:evaluate(r,obs,lock) for k,r in tests.items()}
    forward=g.load_minutes(cache=HERE.parent/"16-forward/cache/gauge")
    for month in ("january","march"):
        panel=read(HERE/f"{month}-raw.csv.gz")
        if not all(r["y"]==int(forward[g.issue_time(r["scan"])+30*g.MINUTE]>0) for r in panel):
            raise ValueError(f"{month} targets do not match gauge")
        out[f"dense_{month}"]=evaluate(panel,forward,lock)
    (HERE/"winter-fit-scores.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    for k,m in out.items():
        print(k,m["gain_vs_growth"],m["gain_vs_live"],flush=True)

if __name__=="__main__":
    main()
