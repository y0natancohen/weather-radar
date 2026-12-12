"""Transfer upper-range shrinkage to the growth forecasts at shorter horizons."""
import csv
from datetime import date
import gzip
import json

import numpy as np
import hinge
from recalibrate import G, HERE, PREV, score, trajectory

LEADS=(5,10,15,30)
OBS={"winter":"13-winter","january":"16-forward","february":"07-point","march":"16-forward"}


def panel(period):
    obs=G.load_minutes(HERE.parent/OBS[period]/"cache/gauge")
    with gzip.open(PREV/f"{period}-raw.csv.gz","rt") as f:
        rows=[r for r in csv.DictReader(f) if r["horizon"]=="30" and r.get("supported","1")=="1" and r["y"]!=""]
    out={}
    for h in LEADS:
        values=[]
        for r in rows:
            t=G.issue_time(r["scan"])+h*G.MINUTE
            if t not in obs:continue
            values.append(dict(horizon=h,live=float(r[f"live{h+10}"]),growth=float(r[f"growth{h+10}"]),y=int(obs[t]>0),day=t.astimezone(G.ZONE).date().toordinal()))
        days=np.array([r["day"] for r in values]);y=np.array([r["y"] for r in values])
        live=G.base(values,"reference");p=G.base(values,"finalist")
        out[h]=(days,y,live,p,p)
    return out


def main():
    winter=panel("winter");lock={}
    for h,(day,y,_,p,_) in winter.items():
        d=day-date(2025,1,5).toordinal()
        cv={}
        for family in hinge.FAMILIES:
            q=np.full_like(p,np.nan)
            for start in range(0,56,14):
                a=(d<start-1)|(d>=start+15);b=(start<=d)&(d<start+14)
                q[b]=hinge.forecast(p[b],family,hinge.fit(p[a],y[a],family))
            if not np.isfinite(q).all():raise ValueError("Incomplete scoring")
            cv[family]=dict(brier=float(((q-y)**2).mean()),nll=float(-np.log(np.where(y,q,1-q)).mean()))
        winner=min(cv,key=lambda k:cv[k]["brier"])
        lock[str(h)]=dict(family=winner,coefficients=hinge.fit(p,y,winner),cv=cv)
    dest=HERE/"short-hinge-lock.json"
    if dest.exists() and json.loads(dest.read_text())!=lock:raise ValueError("Changed lock")
    dest.write_text(json.dumps(lock,indent=2)+"\n")
    parts={k:panel(k) for k in ("january","february","march")}
    obs=G.load_minutes(trajectory.POINT/"cache/gauge")
    out={}
    for h in LEADS:
        model=lock[str(h)]
        dense=score([v[h] for v in parts.values()],model,hinge.forecast)
        sets={}
        for split in ("selection","november"):
            rows,_=trajectory.load(split,h,obs)
            p=G.base(rows,"finalist");q=hinge.forecast(p,model["family"],model["coefficients"])
            sets[split]=G.evaluate(rows,dict(growth=p,live=G.base(rows,"reference"),challenger=q),np.ones(len(p),bool),obs)
        out[h]=dict(dense=dense,**sets)
    (HERE/"short-hinge.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")

if __name__=="__main__":main()
