"""Transfer delayed local gauge amounts across additional fixed radar verification calendars."""
from collections import defaultdict
import csv
from functools import lru_cache
import gzip
import json
import numpy as np
from scipy.special import expit,logit
import radar_stations as rs

HERE,R,G=rs.HERE,rs.R,rs.G
ARMS=("unchanged","amount","recency","saturation","by_radar","trend")
@lru_cache(maxsize=1)
def gauge():
    obs=G.load_minutes(R/"07-point/cache/gauge")
    for folder in (R/"13-winter/cache/gauge",R/"16-forward/cache/gauge",R/"08-point/cache/epoch/gauge"):
        for t,mm in G.load_minutes(cache=folder).items():
            if t in obs and obs[t]!=mm:raise ValueError("Conflicting coastal gauge readings")
            obs[t]=mm
    return obs

@lru_cache(maxsize=40000)
def history(scan):
    t=G.issue_time(scan).astimezone(rs.WINTER)-35*G.MINUTE
    end=t-(t.minute%10)*G.MINUTE
    obs=gauge()
    return np.array([obs.get(end-i*G.MINUTE,np.nan) for i in range(60)])

def prepare(rows):
    p=G.base(rows,"finalist")
    raw=np.vstack([history(r["scan"]) for r in rows])
    ready=np.isfinite(raw[:,:30]).all(axis=1)
    last=np.where(ready[:,None],raw[:,:30],0)
    amt=np.log1p(last.sum(axis=1))
    old=raw[:,30:];prev=np.where(np.isfinite(old).all(axis=1),np.log1p(np.nansum(old,axis=1)),amt)
    return p,ready,dict(unchanged=np.zeros((len(p),1)),amount=amt[:,None],recency=np.log1p(last@np.exp(-np.arange(30)/12))[:,None],
          saturation=(1-np.exp(-last.sum(axis=1)))[:,None],by_radar=np.column_stack((amt*(1-p),amt*p)),
          trend=np.column_stack((amt,np.where(ready,amt-prev,0))))

def sampled(k):
    return rs.trajectory.load(k,15,gauge())[0]

def sets():
    for k in ("selection","february","november"):yield k,sampled(k)
    for fname in ("panel","new-epoch"):
        by=defaultdict(list)
        with gzip.open(R/f"08-point/{fname}.csv.gz","rt") as f:
            for r in csv.DictReader(f):
                if r["horizon"]!="15" or r.get("age","10")!="10":continue
                by[r["split"]+"_"+r["sampling"]].append(dict(scan=r["scan"],horizon=15,w=float(r["w"]),y=int(r["y"]),growth=float(r["growth"]),live=float(r["live"])))
        yield from by.items()
    pooled=[]
    for k in ("winter","january","february","march"):
        with gzip.open(R/f"21-long/{k}-raw.csv.gz","rt") as f:
            rows=[]
            for r in csv.DictReader(f):
                if r["horizon"]!="30" or r.get("supported","1")!="1" or r["y"]=="":continue
                t=G.issue_time(r["scan"])+15*G.MINUTE
                if t not in gauge():continue
                rows.append(dict(scan=r["scan"],horizon=15,w=1,y=int(gauge()[t]>0),growth=float(r["growth25"]),live=float(r["live25"])))
        yield "dense_"+k,rows
        if k!="winter":pooled.extend(rows)
    yield "dense_forward",pooled

def run():
    a,b=sampled("train_old"),sampled("train");pa,_,xa=prepare(a);pb,_,xb=prepare(b)
    cv={k:G.brier(b,expit(logit(pb)+xb[k]@rs.fit(a,pa,xa[k]))) for k in ARMS}
    arm=min(cv,key=cv.__getitem__);w=rs.fit(a+b,np.r_[pa,pb],np.vstack((xa[arm],xb[arm])))
    locks=dict(shape=dict(arm=arm,weights=w,cv=cv),raw=dict(arm="amount",weights=json.loads((HERE/"radar-lock.json").read_text())["15"]["weights"]))
    dest=HERE/"coast-lock.json"
    if dest.exists() and json.loads(dest.read_text())!=locks:raise ValueError("Changed coast model")
    dest.write_text(json.dumps(locks,indent=2)+"\n")
    out={}
    for k,rows in sets():
        if len({r["scan"] for r in rows})!=len(rows):raise ValueError("Duplicate issue")
        p,ready,x=prepare(rows);out[k]={}
        for name,m in locks.items():
            q=expit(logit(p)+x[m["arm"]]@m["weights"]);changed=np.abs(q-p)>1e-8
            met=G.evaluate(rows,dict(growth=p,live=G.base(rows,"reference"),challenger=q),ready,gauge())
            met.update(changed=int(changed.sum()),changed_wet=int(sum(r["y"] for r,v in zip(rows,changed) if v)))
            out[k][name]=met
    (HERE/"coast-scores.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")

if __name__=="__main__":run()
