"""Fit same-target short-lead revision blends on dense winter clocks and verify on later dates."""
import csv
from datetime import date, datetime, timedelta
import gzip
import json
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"11-gauge"))
import trial as g
from tournament import predict

DATES={"winter":("2025-01-05","2025-03-02"),"january":("2026-01-19","2026-02-01"),"march":("2026-03-01","2026-03-16")}
ARMS=("fresh","linear","asymmetric","size_gate")
MIN=timedelta(minutes=1)


def load(period,h):
    winter=period=="winter"
    src=HERE.parent/("15-census" if winter else "16-forward")
    obs=g.load_minutes(cache=(HERE.parent/"13-winter" if winter else src)/"cache/gauge")
    start,end=map(date.fromisoformat,DATES[period])
    with gzip.open(src/"predictions.csv.gz","rt") as f:
        records=[r for r in csv.DictReader(f) if winter or r["period"]==period]
    usable=[r for r in records if r["supported"]=="1"]
    older={}
    for lead,col in [(5,"growth5"),(10,"lag15"),(15,"growth15")]:
        calibrated=g.base([dict(horizon=lead,growth=float(r[col])) for r in usable],"finalist")
        for r,p in zip(usable,calibrated,strict=True):
            issue=g.issue_time(r["scan"])
            older[issue,issue+lead*MIN]=p
    known=[]
    for r in records:
        issue=g.issue_time(r["scan"])
        target=issue+h*MIN
        if target.astimezone(g.ZONE).date()>=end or target not in obs:
            continue
        y=int(obs[target]>0)
        available=r["supported"]=="1"
        fresh=older[issue,target] if available else None
        live=float(r["p_live" if winter else "p_live5"]) if h==5 and available else None
        if h==5 and available:
            np.testing.assert_allclose(fresh,float(r["p_growth" if winter else "p_growth5"]),atol=1e-12,rtol=0)
        prior=older.get((issue-5*MIN,target))
        extra=older.get((issue-10*MIN,target)) if h==5 else None
        known.append((target,y,fresh,live,prior,extra))
    return known


def values(records,offset):
    usable=[r for r in records if r[2] is not None]
    y=np.array([r[1] for r in usable])
    p=np.array([r[2] for r in usable])
    old=np.array([r[offset] if r[offset] is not None else r[2] for r in usable])
    return usable,y,p,old-p


def groups(arm,d):
    if arm=="asymmetric":return [d>0,d<=0]
    if arm=="size_gate":return [abs(d)>.05,abs(d)<=.05]
    return [np.ones(len(d),bool)]


def fit(arm,y,p,d):
    if arm=="fresh":return [0.]
    return [float(np.clip((d[m]@(y[m]-p[m]))/(d[m]@d[m]),0,1)) if np.any(d[m]) else 0. for m in groups(arm,d)]


def apply(arm,p,d,w):
    q=p.copy()
    for scale,m in zip(w,groups(arm,d),strict=True):
        q[m]+=scale*d[m]
    return q


def train(records,h):
    candidates=[]
    for offset in ((4,5) if h==5 else (4,)):
        rows,y,p,d=values(records,offset)
        days=np.array([(r[0].astimezone(g.ZONE).date()-date(2025,1,5)).days for r in rows])
        for arm in ARMS:
            q=np.full(len(y),np.nan)
            for first in range(0,56,14):
                train=(days<first-1)|(days>=first+15)
                val=(days>=first)&(days<first+14)
                q[val]=apply(arm,p[val],d[val],fit(arm,y[train],p[train],d[train]))
            if np.isnan(q).any():raise ValueError("Invalid winter days")
            candidates.append(dict(arm=arm,offset=offset,weights=fit(arm,y,p,d),cv=float(np.mean((q-y)**2))))
    return dict(winner=min(candidates,key=lambda a:a["cv"]),candidates=candidates,n=len(y),wet=int(sum(y)))


def panel(records,h,lock,period):
    spec=lock["winner"]
    rows,y,p,d=values(records,spec["offset"])
    q=apply(spec["arm"],p,d,spec["weights"])
    probs={"growth":p,"challenger":q}
    if h==5:probs["live"]=np.array([r[3] for r in rows])
    brier={k:float(np.mean((v-y)**2)) for k,v in probs.items()}
    nll={k:float(-np.mean(np.log(np.where(y,v,1-v)))) for k,v in probs.items()}
    loss=[(p-y)**2,(probs["live" if h==5 else "growth"]-y)**2,(q-y)**2]
    start,end=map(date.fromisoformat,DATES[period])
    blocks=np.zeros((((end-start).days+1)//2,4))
    days=[r[0].astimezone(g.ZONE).date() for r in rows]
    np.add.at(blocks,[(day-start).days//2 for day in days],np.column_stack([np.ones(len(y)),*loss]))
    gains=g.gain_intervals([blocks])
    out=dict(n=len(y),planned_known=len(records),missing_fresh=len(records)-len(rows),missing_older=sum(r[spec["offset"]] is None for r in rows),
             wet=int(sum(y)),wet_dates=len({day for day,v in zip(days,y) if v}),mean_probability={k:float(v.mean()) for k,v in probs.items()},
             brier=brier,nll=nll,observed=float(y.mean()),gain_vs_growth=gains["reference"],
             wet_gain_contribution=float(np.mean(y*(loss[0]-loss[2]))),dry_gain_contribution=float(np.mean((1-y)*(loss[0]-loss[2]))))
    delta=loss[0]-loss[2]
    out["cases"]={}
    for name,i in (("largest_gain",int(np.argmax(delta))),("largest_loss",int(np.argmin(delta)))):
        out["cases"][name]=dict(target=rows[i][0].astimezone(g.ZONE).isoformat(),wet=int(y[i]),fresh=float(p[i]),challenger=float(q[i]),older=rows[i][spec["offset"]])
    if h==5:out["gain_vs_live"]=gains["climatology"]
    climate_lock=json.loads((HERE.parent/"07-point/lock.json").read_text())["climatology"]
    climate=float(predict([dict(age=10,horizon=h,features={})],climate_lock)[0])
    missing=[r for r in records if r[2] is None]
    extra=sum((climate-r[1])**2 for r in missing)
    out["all_known_brier_equal_climatology_when_current_missing"]={k:(v*len(rows)+extra)/len(records) for k,v in brier.items()}
    return out,blocks


def main():
    lock={h:train(load("winter",h),h) for h in (5,10)}
    path=HERE/"short-lock.json"
    payload=json.dumps(lock,indent=2,allow_nan=False)+"\n"
    if path.exists() and path.read_text()!=payload:raise ValueError("Lock differs")
    path.write_text(payload)
    report={}
    for h in (5,10):
        report[h]={}
        strata=[]
        for period in ("january","march"):
            report[h][period],block=panel(load(period,h),h,lock[h],period)
            strata.append(block)
        gains=g.gain_intervals(strata)
        report[h]["pooled_gain_vs_growth"]=gains["reference"]
        if h==5:report[h]["pooled_gain_vs_live"]=gains["climatology"]
        panels=[report[h][p] for p in ("january","march")]
        n=sum(p["n"] for p in panels)
        models=panels[0]["brier"]
        pooled=dict(n=n,wet=sum(p["wet"] for p in panels),wet_days=sum(p["wet_dates"] for p in panels),
                    scores={k:{m:sum(p[m][k]*p["n"] for p in panels)/n for m in ("brier","nll","mean_probability")} for k in models},
                    gain_vs_growth=gains["reference"])
        if h==5:pooled["gain_vs_live"]=gains["climatology"]
        report[h]["pooled"]=pooled
    (HERE/"short-scores.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")

if __name__=="__main__":
    main()
