"""Estimate exact-minute rain probabilities during radar outages from delayed station history."""
import csv
from datetime import date
from functools import lru_cache
import gzip
import json
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
R=HERE.parent
sys.path.insert(0,str(R/"11-gauge"))
import trial as g
from tournament import predict

PERIODS={"winter":("2025-01-05","2025-03-02","13-winter","15-census"),
         "january":("2026-01-19","2026-02-01","16-forward","16-forward"),
         "february":("2026-02-01","2026-03-01","07-point","21-long"),
         "march":("2026-03-01","2026-03-16","16-forward","16-forward")}
LEADS=(5,10,15,30,60)
FAMILIES=("constant","recent","recency","recency_rate")
CLIMATE=json.loads((R/"07-point/lock.json").read_text())["climatology"]

@lru_cache(maxsize=3)
def station_archive(cache):
    folder=R/cache/"cache/gauge"
    if cache=="13-winter":return g.load_minutes(cache=folder)
    return g.load_minutes(cache=R/"16-forward/cache/gauge",extra_dir=R/"07-point/cache/gauge")


def clock(period,delay):
    lo,hi,cache,source=PERIODS[period]
    lo,hi=map(date.fromisoformat,(lo,hi))
    obs=station_archive(cache)
    name="february-raw.csv.gz" if period=="february" else "predictions.csv.gz"
    with gzip.open(R/source/name,"rt") as stream:
        rows=[r for r in csv.DictReader(stream) if period!="february" or r["horizon"]=="30"]
    origin=[]; seen=set()
    for row in rows:
        time=g.issue_time(row["scan"])
        if not lo<=time.astimezone(g.ZONE).date()<hi:continue
        if time in seen:raise ValueError("Duplicate issue")
        seen.add(time)
        hist=[obs.get(time-(delay+i)*g.MINUTE) for i in range(60)]
        known=None not in hist
        tips=np.flatnonzero(np.array(hist,float)>0) if known else []
        gap=int(tips[0]) if len(tips) else 60
        origin.append((time,int(row["supported"]),known,gap,len(tips)))
    panels={}
    for h in LEADS:
        vals=[]
        for time,support,known,gap,tips in origin:
            target=time+h*g.MINUTE;day=target.astimezone(g.ZONE).date()
            if target in obs and lo<=day<hi:
                vals.append((day.toordinal(),support,known,gap,tips,int(obs[target]>0)))
        panels[h]=np.array(vals)
    return panels


def regime(v,family):
    gap=v[:,3]
    if family=="constant":return np.zeros(len(v),int)
    if family=="recent":return (gap<30).astype(int)
    part=np.searchsorted([5,15,30,60],gap,side="right")
    return part if family=="recency" else part+5*(v[:,4]>=3)


def fit(v,family):
    rate=(v[:,5].sum()+.5)/(len(v)+1)
    a=v[v[:,2]==1];i=regime(a,family)
    return dict(family=family,rate=float(rate),probs=((np.bincount(i,weights=a[:,5],minlength=10)+50*rate)/
               (np.bincount(i,minlength=10)+50)).tolist())

def forecast(v,lock):
    return np.where(v[:,2],np.asarray(lock["probs"])[regime(v,lock["family"])],lock["rate"])


def scores(groups,lock,h,mask):
    blocks=[];all_vals=[]
    prior=float(predict([dict(age=10,horizon=h,features={})],CLIMATE)[0])
    for v in groups:
        selected=np.ones(len(v),bool) if mask=="all" else v[:,1]==int(mask=="supported")
        rows=v[selected];y=rows[:,5];q=forecast(rows,lock)
        values=np.column_stack((np.full(len(rows),prior),np.full(len(rows),lock["rate"]),q))
        sums=np.column_stack((np.ones(len(y)),(values-y[:,None])**2))
        b=np.zeros(((v[:,0].max()-v[:,0].min())//2+1,4))
        np.add.at(b,(rows[:,0]-v[:,0].min())//2,sums);blocks.append(b)
        all_vals.extend(zip(rows[:,0],y,rows[:,2],*values.T))
    a=np.array(all_vals);y=a[:,1];metrics={}
    for j,name in enumerate(("archived_constant","winter_constant","gauge"),3):
        p=a[:,j];loss=(p-y)**2
        metrics[name]=dict(brier=float(loss.mean()),nll=float(-np.log(np.where(y,p,1-p)).mean()),mean=float(p.mean()),wet=float((y*loss).mean()),dry=float(((1-y)*loss).mean()))
    gains=g.gain_intervals(blocks)
    return dict(n=len(y),wet=int(y.sum()),wet_dates=len(set(a[y==1,0])),history=int(a[:,2].sum()),scores=metrics,vs_archived=gains["reference"],vs_winter=gains["climatology"])

def main():
    winter=clock("winter",20);lock={}
    for h,v in winter.items():
        d=v[:,0]-date(2025,1,5).toordinal();cv={}
        for family in FAMILIES:
            q=np.full(len(v),np.nan)
            for start in range(0,56,14):
                train=(d<start-1)|(d>=start+15);validate=(d>=start)&(d<start+14)
                q[validate]=forecast(v[validate],fit(v[train],family))
            if not np.isfinite(q).all():raise ValueError("Unscored winter issue")
            cv[family]=float(((q-v[:,5])**2).mean())
        win=min(cv,key=cv.__getitem__)
        lock[str(h)]=dict(**fit(v,win),cv=cv,n=len(v))
    path=HERE/"gauge-lock.json"
    if path.exists() and json.loads(path.read_text())!=lock:raise ValueError("Lock changed")
    path.write_text(json.dumps(lock,indent=2)+"\n")
    out={}
    for delay in (20,40):
        panels=[clock(period,delay) for period in ("january","february","march")]
        out[delay]={h:{k:scores([p[h] for p in panels],lock[str(h)],h,k) for k in ("all","outage","supported")} for h in LEADS}
        if delay==20:
            for h in LEADS:
                gap=out[20][h]["outage"]
                out[20][h]["full_calendar_gain_if_radar_unchanged"]=(gap["vs_archived"]["brier_gain"]*gap["n"]/out[20][h]["all"]["n"])
    (HERE/"gauge-scores.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")

if __name__=="__main__":main()
