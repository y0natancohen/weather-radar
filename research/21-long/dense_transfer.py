"""Verify locked long-horizon forecasts on subsequent minutes of the archived winter clock."""
from concurrent.futures import ProcessPoolExecutor
import csv
from datetime import datetime
import gzip
import json
from pathlib import Path
import numpy as np

import february as fe
import path as path_model
import neighborhood as nb

HERE=fe.HERE; G=fe.G


def extract(name,source,obs,lo,hi):
    dest=HERE/(name+"-raw.csv.gz")
    if dest.exists():return dest
    with gzip.open(source/"predictions.csv.gz","rt") as f:
        scans=[r["scan"] for r in csv.DictReader(f) if r["supported"]=="1" and lo<=G.issue_time(r["scan"])<hi]
    folder=source/"cache/radar"
    jobs=[tuple(folder/(t+".png") for t in fe.forecast.winter.input_stamps(s)) for s in scans]
    tmp=dest.with_suffix(".part")
    with ProcessPoolExecutor(4,initializer=fe.forecast.single_thread) as pool,gzip.open(tmp,"wt",newline="") as stream:
        w=csv.writer(stream);w.writerow(("scan","horizon","y",*fe.RAW,*fe.EXTRA))
        for scan,fields in zip(scans,pool.map(fe.project,jobs,chunksize=24),strict=True):
            for h,x in zip((30,60),fields,strict=True):
                target=G.issue_time(scan)+h*G.MINUTE
                if target<hi and target in obs:
                    w.writerow((scan,h,int(obs[target]>0),*map(float,x)))
    tmp.replace(dest)
    return dest


def evaluate(raw,obs,lo,hi,nlock,plock):
    out={}
    for h in (30,60):
        rows=[dict(scan=r["scan"],horizon=h,w=1,y=int(r["y"]),**{k:float(r[k]) for k in fe.RAW+fe.EXTRA}) for r in raw if int(r["horizon"])==h]
        y=np.array([r["y"] for r in rows])
        if not all(y[i]==int(obs[G.issue_time(r["scan"])+h*G.MINUTE]>0) for i,r in enumerate(rows)):
            raise ValueError("Exact-minute label mismatch")
        score,prob=nb.score(rows,nlock[str(h)],obs)
        shape=path_model.design([path_model.path_shape({lead:(r["growth"+str(lead)],r["live"+str(lead)]) for lead in fe.LEADS},h) for r in rows])
        model=plock[str(h)]
        prob["path"]=path_model.forecast(rows,h,shape[model["winner"]],model["coef"])
        groups=np.array([((G.issue_time(r["scan"])+h*G.MINUTE).astimezone(G.ZONE).date()-lo.date()).days for r in rows])
        out[h]={}
        for k in ("challenger","path"):
            forecast=dict(growth=prob["growth"],live=prob["live"],challenger=prob[k])
            m=G.evaluate(rows,forecast,np.ones(len(rows),bool),obs)
            sums=np.column_stack([np.ones(len(y)),*[(forecast[p]-y)**2 for p in ("growth","live","challenger")]])
            blocks=np.zeros((((hi.date()-lo.date()).days+1)//2,4))
            np.add.at(blocks,groups//2,sums)
            gains=G.gain_intervals([blocks])
            m.update(gain_vs_growth=gains["reference"],gain_vs_live=gains["climatology"])
            m["fortnights"]=[]
            for b in sorted(set(groups//14)):
                use=groups//14==b
                s=sums[use].sum(axis=0)
                m["fortnights"].append(dict(n=int(s[0]),wet=int(y[use].sum()),vs_growth=1-s[3]/s[1],vs_live=1-s[3]/s[2]))
            out[h][k]=m
    return out


def run(name):
    nlock=json.loads((HERE/"neighborhood-lock.json").read_text())
    plock=json.loads((HERE/"path-lock.json").read_text())
    periods={"winter":("2025-01-05","2025-03-02"),"february":("2026-02-01","2026-03-01"),"january":("2026-01-19","2026-02-01"),"march":("2026-03-01","2026-03-16")}
    lo,hi=(datetime.fromisoformat(t).replace(tzinfo=G.ZONE) for t in periods[name])
    if name=="winter":
        obs=G.load_minutes(cache=HERE.parent/"13-winter/cache/gauge")
        dest=extract(name,HERE.parent/"15-census",obs,lo,hi)
    elif name=="february":
        obs=G.load_minutes(HERE.parent/"07-point/cache/gauge"); dest=HERE/"february-raw.csv.gz"
    else:
        source=HERE.parent/"16-forward"
        obs=G.load_minutes(cache=source/"cache/gauge")
        dest=extract(name,source,obs,lo,hi)
    with gzip.open(dest,"rt") as f:
        raw=[r for r in csv.DictReader(f) if r.get("supported","1")=="1" and r["y"]!=""]
    scores=evaluate(raw,obs,lo,hi,nlock,plock)
    (HERE/(name+"-transfer.json")).write_text(json.dumps(scores,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    import sys
    run(sys.argv[1])
