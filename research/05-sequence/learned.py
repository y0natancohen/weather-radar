"""Learn an interaction correction to the previous best storm-growth forecast."""
import hashlib
import json
from pathlib import Path
import sys
from datetime import datetime

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from loop import bank, CENTRAL, diagnostic, scores

OUT=HERE/"learned"
KEYS=("combined","live","blur1","blur6","current","persistence","rank","speed","correction","vx","vy")
THRESHOLDS=(.25,.30,.35,.40,.45,.50)
RIDGE=.001


def inputs(f):
    base=f["combined"]
    smooth=f["live"]
    small=f["blur1"]-smooth
    broad=f["blur6"]-smooth
    lag=f["persistence"]-smooth
    wet=f["past"].astype(np.float32)
    spatial_history=wet.mean(axis=-3)
    local_wet=wet[...,3,:,:]
    contrast=np.abs(small)
    velocity=np.minimum(f["speed"]/4,2)
    intensity=np.clip(f["rank"]/5,0,2)
    correction=f["correction"]
    return np.stack((np.ones_like(base),base,base**2,smooth,small,broad,lag,
                     intensity,velocity,correction,local_wet,spatial_history,
                     local_wet*base,(local_wet-spatial_history)*base,
                     small*velocity,lag*velocity,broad*contrast,
                     intensity*(1-base),np.maximum(correction,0),np.minimum(correction,0),
                     np.clip(f["vx"]/5,-2,2)*broad,np.clip(f["vy"]/5,-2,2)*broad,
                     np.maximum(f["current"]-smooth,0)),axis=-1)


def params(X,y,w,offset):
    w=w/w.sum()
    X=np.asarray(X,dtype=np.float64)
    def obj(beta):
        logits=offset+X@beta
        err=np.logaddexp(0,logits)-y*logits
        penalty=RIDGE*(beta@beta)/2
        grad=X.T @ (w*(expit(logits)-y))+RIDGE*beta
        return w@err+penalty,grad
    fit=minimize(obj,np.zeros(X.shape[-1]),jac=True,method="L-BFGS-B",options={"maxiter":120,"ftol":1e-10,"gtol":1e-7})
    if not fit.success:
        raise RuntimeError(fit.message)
    return fit.x


def offset(base):
    return logit(np.clip(base,.004,.996))


def correction(f,coef):
    return expit(offset(f["combined"])+inputs(f) @ coef)


def predict(f, minute, model):
    base=f["combined"]
    alpha=float(np.interp(minute,[10,15,30],[0,1,0],left=0,right=0))
    if alpha==0:
        return base
    # Map the fitted operating point to the frozen parent's cutoff at this lead.
    corrected=expit(logit(np.clip(correction(f,np.asarray(model["coef"])),1e-7,1-1e-7))-
                    logit(model["threshold"])+logit(float(np.interp(minute,[10,15,30],[.35,.35,.30]))))
    return np.asarray((1-alpha)*base+alpha*corrected,dtype=np.float32)


def main():
    f,files=bank()
    truth=f["sequence"][:,2].astype(bool)
    days=np.array([(datetime.strptime(p.stem,"%Y%m%d%H%M")-datetime(2025,11,24)).days for p in files])
    rng=np.random.default_rng(9875)
    mats=[]; ys=[]; weights=[]; d=[]; offsets=[]
    for i,day in enumerate(days):
        one={k:f[k][i] for k in (*KEYS,"past")}
        ix=CENTRAL | (rng.uniform(size=CENTRAL.shape)<1/12)
        mats.append(inputs(one)[ix])
        ys.append(truth[i][ix])
        weights.append(np.where(CENTRAL[ix],.6/CENTRAL.sum(),12*.4/(~CENTRAL).sum()))
        d.append(np.full(ix.sum(),day)); offsets.append(offset(one["combined"][ix]))
    X,y,w,day,ofs=map(np.concatenate,(mats,ys,weights,d,offsets))
    oof=np.zeros(truth.shape,dtype=np.float32)
    def predict_indices(indices,coef,target):
        for i in indices:
            target[i]=correction({k:f[k][i] for k in (*KEYS,"past")},coef)
    train_days=[]
    for fold in range(4):
        keep=(day<fold*7-1)|(day>(fold+1)*7)
        hold=(days//7==fold)
        train_days.append({"fold":fold,"train":sorted(map(int,np.unique(day[keep]))),"test":sorted(map(int,np.unique(days[hold])))})
        predict_indices(np.flatnonzero(hold),params(X[keep],y[keep],w[keep],ofs[keep]),oof)
    def choose(ix, predictions):
        ranking={th:scores(predictions>=th,truth,ix)["weighted"] for th in THRESHOLDS}
        return max(THRESHOLDS,key=lambda t:(ranking[t],-abs(.35-t)))
    threshold=choose(slice(None),oof)
    rolling=np.zeros_like(truth)
    for fold in range(4):
        inner=np.zeros_like(oof)
        outer_train=(day<fold*7-1)|(day>(fold+1)*7)
        inner_origins=(days<fold*7-1)|(days>(fold+1)*7)
        for inner_fold in range(4):
            if inner_fold==fold:
                continue
            fit=outer_train & ((day<inner_fold*7-1)|(day>(inner_fold+1)*7))
            held=inner_origins & (days//7==inner_fold)
            predict_indices(np.flatnonzero(held),params(X[fit],y[fit],w[fit],ofs[fit]),inner)
        th=choose(inner_origins,inner)
        held=days//7==fold
        rolling[held]=oof[held]>=th
        train_days[fold]["nested_threshold"]=th
    base=f["combined"]>=.35
    def summary(pred):
        return [scores(pred,truth,i) for i in (slice(None),days<14,days>=14)]
    coef=params(X,y,w,ofs)
    model={"coef":coef.tolist(),"threshold":threshold,"source":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (OUT/"freeze.json").write_text(json.dumps(model,indent=2))
    audit=diagnostic(f,(oof>=threshold).astype(np.float32))
    res={"baseline":summary(base),"candidate":summary(oof>=threshold),"fixed_035":summary(oof>=.35),
         "nested_threshold":summary(rolling),"before":diagnostic(f,f["combined"]),"after":audit,"folds":train_days,"threshold":threshold}
    (OUT/"dev.json").write_text(json.dumps(res,indent=2))
    print({k:[round(row["weighted"],5) for row in res[k]] for k in ("baseline","candidate","fixed_035","nested_threshold")},threshold,flush=True)


if __name__=="__main__":
    main()
