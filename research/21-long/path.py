"""Fit exact-minute probabilities using the path of echo projections from a single radar issue."""
import csv
import gzip
import json
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit,logit

HERE=Path(__file__).resolve().parent
POINT=HERE.parent/"07-point"
sys.path.insert(0,str(HERE.parent/"11-gauge"))
import trial as g

LEADS=(15,30,60)
ARMS=("fresh","trend","path_mean","path_peak","shape")


def load(split,h,obs):
    w=json.loads((POINT/f"{split}-design.json").read_text())["weights"]
    fields={}
    with gzip.open(POINT/f"{split}-features.csv.gz","rt") as stream:
        for r in csv.DictReader(stream):
            fields.setdefault(r["scan"],{})[int(r["scan_lead"])]=(float(r["growth"]),float(r["live"]))
    rows=[]; vectors=[]
    for scan,projections in sorted(fields.items()):
        t=g.issue_time(scan)+h*g.MINUTE
        target=h+10
        current,live=projections[target]
        rows.append(dict(scan=scan,horizon=h,w=w[scan],y=int(obs[t]>0),growth=current,live=live))
        vectors.append(path_shape(projections,h))
    return rows,design(vectors)


def path_shape(projections,h):
    target=h+10
    idx=int(h==60)
    v=projections[target][idx]
    earlier=np.array([projections[k][idx] for k in sorted(projections) if 10<=k<target])
    return [earlier[-1]-v,earlier.mean()-v,earlier.max()-v]


def design(vectors):
    old=np.array(vectors)
    return dict(fresh=np.zeros((len(vectors),1)),trend=old[:,:1],path_mean=old[:,1:2],path_peak=old[:,2:3],shape=old)


def baseline(rows,h):
    return g.base(rows,"reference" if h==60 else "finalist")


def fit(rows,h,x):
    y=np.array([r["y"] for r in rows]); w=np.array([r["w"] for r in rows],float); w/=w.sum()
    z=logit(baseline(rows,h))
    def fun(b):
        p=expit(z+x@b); err=p-y
        return w@(err*err)+.0002*(b@b),x.T@(2*w*err*p*(1-p))+.0004*b
    result=minimize(fun,np.zeros(x.shape[1]),jac=True,bounds=[(-3,3)]*x.shape[1],method="L-BFGS-B",options=dict(ftol=1e-15,gtol=1e-9))
    if not result.success: raise ValueError(result.message)
    return result.x.tolist()


def forecast(rows,h,x,b):
    return expit(logit(baseline(rows,h))+x@b)


def main():
    obs=g.load_minutes(POINT/"cache/gauge"); locked={}
    for h in LEADS:
        a,xa=load("train_old",h,obs); b,xb=load("train",h,obs)
        cv={arm:g.brier(b,forecast(b,h,xb[arm],fit(a,h,xa[arm]))) for arm in ARMS}
        winner=min(cv,key=cv.__getitem__)
        coef=fit(a+b,h,np.vstack((xa[winner],xb[winner])))
        locked[str(h)]=dict(winner=winner,coef=coef,dev=cv)
    lock=HERE/"path-lock.json"
    if lock.exists() and json.loads(lock.read_text())!=locked: raise ValueError("Changed path lock")
    lock.write_text(json.dumps(locked,indent=2)+"\n")
    scores={}
    for split in ("selection","february","november"):
        scores[split]={}
        for h in LEADS:
            rows,x=load(split,h,obs)
            model=locked[str(h)]
            p=forecast(rows,h,x[model["winner"]],model["coef"])
            scores[split][str(h)]=g.evaluate(rows,dict(growth=g.base(rows,"finalist"),live=g.base(rows,"reference"),challenger=p),np.ones(len(p),bool),obs)
    (HERE/"path-scores.json").write_text(json.dumps(scores,indent=2,allow_nan=False)+"\n")

if __name__=="__main__":
    main()
