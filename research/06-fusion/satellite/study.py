"""Fit and compare weather-conditional threshold adjustments on clock-sampled radar origins."""
import argparse
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import numpy as np
from fields import HERE,BANK,CENTRAL,fields
from models import counts
from study_home import HOME

FAMILIES=("intercept","local","west","trend","upwind","growth","water","combo","binned","cloudmotion","texture")
WEIGHTS=np.array([-.16,-.08,-.04,0,.04,.08,.16])
LEADS=[5,10,15,30,60]
STARTS={"dev":"20251124","selection":"20251222","blind":"20241110"}

def dataset(split,minutes):
    rows=[]
    for p in sorted((BANK/split).glob("*.npz")):
        if int(p.stem[8:10])%6:continue
        with np.load(p) as z:
            i=LEADS.index(minutes)
            row=dict(stamp=p.stem,score=z["combined"][i],truth=z["truth"][i].astype(bool),cutoff=z["cutoff"][i],past=z["past"],after=z["truth"][3])
            row.update(fields(p.stem,minutes,z["vx"][i],z["vy"][i]))
            rows.append(row)
    return rows

def signals(row):
    q=lambda k,mid,width: np.clip((row[k]-mid)/width,-1,1)
    return dict(intercept=np.ones_like(row["score"]),local=q("local",.48,.28),west=q("west",.48,.28),trend=q("trend",0,.15),
                upwind=q("upwind",.48,.28),growth=q("growth",0,.15),water=q("water",.32,.15),
                cloudmotion=q("cloudmotion",.48,.28),texture=q("texture",0,.10),combo=(q("upwind",.48,.28)+q("water",.32,.15)+q("growth",0,.15))/3)

def dimensions(row,family):
    if family=="binned":
        x=row["upwind"]
        return [np.where(np.isfinite(x),zone,0).astype(np.float32) for zone in (x<.35,(x>=.35)&(x<.60),x>=.60)]
    return [np.nan_to_num(signals(row)[family]).astype(np.float32)]

def stat(pred,y):
    hit=pred & y;union=pred | y
    a=hit[CENTRAL].sum();b=union[CENTRAL].sum()
    return np.array([a,b,hit.sum()-a,union.sum()-b])
def csi(c):
    return .6*c[...,0]/np.maximum(c[...,1],1)+.4*c[...,2]/np.maximum(c[...,3],1)
def fit_cache(rows,family):
    base=[];choices=[]
    for row in rows:
        p,y=row["score"],row["truth"]
        raw=stat(p>=row["cutoff"],y)
        base.append(raw)
        trial=[]
        for x in dimensions(row,family):
            trial.append([stat(p+np.float32(w)*x>=row["cutoff"],y)-raw for w in WEIGHTS])
        choices.append(trial)
    return np.array(base),np.array(choices)

def learn(base,choice,ix):
    s=base[ix].sum(axis=0)
    coeff=[]
    for options in choice[ix].sum(axis=0):
        # Favor mild corrections on ties, and shrink independently learned bin adjustments toward zero.
        best=np.argmax(csi(s+options)-.01*np.abs(WEIGHTS))
        coeff.append(int(best))
    return coeff
def centered(s):
    return float(s[0]/max(s[1],1))
def fold_fit(rows,family):
    base,choices=fit_cache(rows,family)
    day=np.array([(datetime.strptime(r["stamp"][:8],"%Y%m%d")-datetime(2025,11,24)).days for r in rows])
    oof=base.copy()
    for fold in range(4):
        test=(day//7)==fold
        coef=learn(base,choices,~test)
        for i,k in enumerate(coef):
            oof[test]+=choices[test,i,k]
    return dict(oof=float(csi(oof.sum(0))),base=float(csi(base.sum(0))),central=centered(oof.sum(0)),basecentral=centered(base.sum(0)),
                weights=WEIGHTS[learn(base,choices,np.ones(len(rows),bool))].tolist())
def evaluate(rows,family,weights):
    daily={};cases=[];errors=[]
    for row in rows:
        p=row["score"]
        adj=sum(w*x for w,x in zip(weights,dimensions(row,family)))
        candidate=np.clip(p+adj,0,1)
        pred=p>=row["cutoff"];new=candidate>=row["cutoff"];truth=row["truth"]
        pair=[counts(s>=row["cutoff"],s,truth,HOME) for s in (p,candidate)]
        key=row["stamp"][:8]
        daily[key]=np.array(pair)+daily.get(key,np.zeros_like(pair,dtype=float))
        cases.append([row["stamp"],int(np.isfinite(row["upwind"]).mean()>.7)])
        change=(new!=pred)&CENTRAL
        if change.any():
            for r,c in np.argwhere(change):
                errors.append(dict(stamp=row["stamp"],y=int(r),x=int(c),truth=int(truth[r,c]),new=int(new[r,c]),score=round(float(p[r,c]),4),delta=round(float(adj[r,c]),4),past=row["past"][:,r,c].tolist(),after30=int(row["after"][r,c])))
    return daily,cases,errors
def summarize(daily,split):
    days=56 if split=="blind" else 28
    start=datetime.strptime(STARTS[split],"%Y%m%d")
    totals=np.zeros((days,2,3,5))
    for day,row in daily.items():totals[(datetime.strptime(day,"%Y%m%d")-start).days]=row
    sums=totals.sum(0)
    def score(a):
        cs=np.divide(a[...,0],a[...,1],out=np.full_like(a[...,0],np.nan),where=a[...,1]>0)
        return .6*cs[...,0]+.4*cs[...,1]
    sims=[];rng=np.random.default_rng(42);blocks=totals.reshape(days//2,2,2,3,5).sum(1)
    for _ in range(2000):
        s=score(blocks[rng.integers(0,len(blocks),len(blocks))].sum(0))
        if np.isfinite(s).all():sims.append(s[1]-s[0])
    return dict(weighted=score(sums).tolist(),central=(sums[:,0,0]/sums[:,0,1]).tolist(),counts=sums.tolist(),
                ci=np.quantile(sims,[.025,.975]).tolist(),draws=len(sims),wet_days=int((totals[:,0,0,2]>0).sum()))
def main():
    out=HERE/"freeze.json"
    if not out.exists():
        fit={}
        for minute in LEADS:
            rows=dataset("dev",minute)
            fit[minute]={family:fold_fit(rows,family) for family in FAMILIES}
        choices=fit[15]
        eligible=[k for k,v in choices.items() if k!="intercept" and v["central"]>=v["basecentral"]]
        finalist=max(eligible or [k for k in choices if k!="intercept"],key=lambda k:choices[k]["oof"])
        out.write_text(json.dumps(dict(fit=fit,finalist=finalist,code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2))
    obj=json.loads(out.read_text());finalist=obj["finalist"];result={}
    for split in ("selection","blind"):
        result[split]={}
        for minute in LEADS:
            rows=dataset(split,minute)
            for family in FAMILIES if split=="selection" else (finalist,):
                weights=obj["fit"][str(minute)][family]["weights"]
                daily,cases,errors=evaluate(rows,family,weights)
                item=summarize(daily,split)
                item.update(origins=len(rows),available_upwind=sum(k for _,k in cases))
                result[split].setdefault(family,{})[minute]=item
                if minute==15:
                    (HERE/f"{split}-{family}-errors.json").write_text(json.dumps(errors))
    (HERE/"results.json").write_text(json.dumps(result,indent=2))
    print(finalist,result["blind"][finalist][15],flush=True)
if __name__=="__main__":main()
