"""Test whether compressing only the upper probability range transfers better."""
import json
from datetime import date
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit,logit
import recalibrate as r

FAMILIES=("unchanged","above_2pct","above_10pct")

def hinge_features(p,family):
    if family=="unchanged":return np.zeros((len(p),1))
    pivot={"above_2pct":.02,"above_10pct":.1}[family]
    return np.maximum(0.,logit(p)-logit(pivot))[:,None]

def forecast(p,family,b):
    return expit(logit(p)+hinge_features(p,family)@b)

def fit(p,y,family):
    if family=="unchanged":return [0.]
    def loss(b):
        return ((forecast(p,family,[b])-y)**2).mean()+.0001*b*b
    opt=minimize_scalar(loss,bounds=(-.9,0.),method="bounded")
    if not opt.success:raise RuntimeError(opt.message)
    return [opt.x]

def run():
    day,y,_,p,_=r.read("winter")
    d=day-date(2025,1,5).toordinal()
    trials={}
    for family in FAMILIES:
        q=np.full_like(p,np.nan)
        for start in range(0,56,14):
            a=(d<start-1)|(d>=start+15)
            b=(d>=start)&(d<start+14)
            q[b]=forecast(p[b],family,fit(p[a],y[a],family))
        if not np.isfinite(q).all():raise ValueError("Incomplete folds")
        trials[family]=dict(brier=float(((q-y)**2).mean()),nll=float(-np.log(np.where(y,q,1-q)).mean()))
    winner=min(trials,key=lambda f:trials[f]["brier"])
    lock=dict(family=winner,coefficients=fit(p,y,winner),trials=trials)
    f=r.HERE/"hinge-lock.json"
    if f.exists() and json.loads(f.read_text())!=lock:raise ValueError("Changed lock")
    f.write_text(json.dumps(lock,indent=2)+"\n")
    parts={k:r.read(k) for k in ("january","february","march")}
    scores={k:r.score([v],lock,forecast) for k,v in parts.items()}
    scores["pooled"]=r.score(list(parts.values()),lock,forecast)
    (r.HERE/"hinge-scores.json").write_text(json.dumps(scores,indent=2,allow_nan=False)+"\n")

if __name__=="__main__":run()
