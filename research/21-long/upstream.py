"""Blend frozen coastal radar forecasts according to the upwind echo scene at issue."""
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path
import csv
import gzip
import json
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
R = HERE.parent
POINT = R / "07-point"
sys.path[:0] = [str(R/"11-gauge"), str(POINT)]
import trial as g
from predictors import X,Y,index_images,RADAR_FOLDERS,ENRICHED
from models import GRID, image_fields
from panels import PERIODS

SPLITS=("train_old","train","selection","february","november")
HORIZONS=(15,30,60)
FAMILIES=("global","west_broad","west_dominates","western_core")
def sector(job):
    scan,path=job
    mask,rank=image_fields(path)
    x,y=GRID[X],GRID[Y]
    # The seaward sector samples a fixed offshore fetch without using future motion.
    west=mask[y-28:y+29,x-80:x-4]
    east=mask[y-28:y+29,x+5:x+81]
    core=rank[y-28:y+29,x-80:x-4]>=5
    return scan,float(west.mean()),float(east.mean()),float(core.mean())


def extract():
    path=HERE/"upstream-features.csv.gz"
    if not path.exists():
        dirs=(*RADAR_FOLDERS,*ENRICHED,POINT/"cache/radar",POINT/"cache/replication/radar")
        files=index_images(dirs)
        scans=sorted({s for split in SPLITS for s in json.loads((POINT/f"{split}-supported.json").read_text())})
        tmp=HERE/"work/upstream.tmp.gz"
        with ProcessPoolExecutor(4) as pool,gzip.open(tmp,"wt",newline="") as stream:
            writer=csv.writer(stream)
            writer.writerow(("scan","west","east","core"))
            writer.writerows(pool.map(sector,[(s,files[s]) for s in scans],chunksize=16))
        tmp.replace(path)
    with gzip.open(path,"rt") as stream:
        return {r["scan"]:tuple(float(r[k]) for k in ("west","east","core")) for r in csv.DictReader(stream)}


def load(split,h,obs):
    weights=json.loads((POINT/f"{split}-design.json").read_text())["weights"]
    with gzip.open(POINT/f"{split}-features.csv.gz","rt") as stream:
        rows=[dict(scan=r["scan"],horizon=h,w=weights[r["scan"]],y=int(obs[g.issue_time(r["scan"])+h*g.MINUTE]>0),
                   growth=float(r["growth"]),live=float(r["live"])) for r in csv.DictReader(stream) if int(r["scan_lead"])==h+10]
    expected=json.loads((POINT/f"{split}-supported.json").read_text())
    if sorted(r["scan"] for r in rows)!=sorted(expected): raise ValueError(split)
    return rows


def gates(family,rows,features):
    west,east,core=np.array([features[r["scan"]] for r in rows]).T
    if family=="global":return np.zeros(len(rows),dtype=int)
    if family=="west_broad":return (west>=.10).astype(int)
    if family=="west_dominates":return ((west>=.02)&(west>=2*east)).astype(int)
    if family=="western_core":return (core>=.02).astype(int)
    raise KeyError(family)


def fit(rows,family,features):
    p=g.base(rows,"reference"); d=g.base(rows,"finalist")-p
    y=np.array([r["y"] for r in rows]);w=np.array([r["w"] for r in rows])
    labels=gates(family,rows,features)
    def coef(use):
        den=w[use]@(d[use]**2)
        return float(np.clip((w[use]*d[use])@(y[use]-p[use])/den,0,1)) if den>0 else 0.
    return [coef(labels==k) for k in range(1 if family=="global" else 2)]


def prediction(rows,family,coef,features):
    p=g.base(rows,"reference")
    return p+np.array(coef)[gates(family,rows,features)]*(g.base(rows,"finalist")-p)


def main():
    features=extract();obs=g.load_minutes(POINT/"cache/gauge")
    lock={}
    for h in HORIZONS:
        old=load("train_old",h,obs);recent=load("train",h,obs)
        dev={k:g.brier(recent,prediction(recent,k,fit(old,k,features),features)) for k in FAMILIES}
        family=min(dev,key=dev.__getitem__)
        lock[h]=dict(family=family,coef=fit(old+recent,family,features),global_coef=fit(old+recent,"global",features),dev=dev,
                     dev_growth=g.brier(recent,g.base(recent,"finalist")),dev_live=g.brier(recent,g.base(recent,"reference")))
    locked=HERE/"upstream-lock.json"
    encoded=json.dumps(lock,indent=2)+"\n"
    if locked.exists() and locked.read_text()!=encoded: raise ValueError("Frozen fit changed")
    locked.write_text(encoded)
    out={}
    pooled={h:[] for h in HORIZONS}
    for split in ("selection","february","november"):
        out[split]={}
        for h in HORIZONS:
            rows=load(split,h,obs); spec=lock[h]
            p=g.base(rows,"finalist");live=g.base(rows,"reference");q=prediction(rows,spec["family"],spec["coef"],features)
            pred=dict(growth=p,live=live,challenger=q,global_blend=prediction(rows,"global",spec["global_coef"],features))
            summary=g.evaluate(rows,pred,np.ones(len(rows),bool),obs)
            w=np.array([r["w"] for r in rows]);y=np.array([r["y"] for r in rows])
            start,end=map(datetime.fromisoformat,PERIODS[split])
            blocks=np.zeros((((end-start).days+1)//2,4))
            day=[((g.issue_time(r["scan"])+h*g.MINUTE).astimezone(g.ZONE).date()-start.date()).days for r in rows]
            np.add.at(blocks,np.array(day)//2,np.column_stack([w,w*(p-y)**2,w*(live-y)**2,w*(q-y)**2]))
            summaries=g.gain_intervals([blocks])
            summary.update(gain_vs_growth=summaries["reference"],gain_vs_live=summaries["climatology"])
            labels=gates(spec["family"],rows,features)
            summary["gate_counts"]=[dict(n=int((labels==k).sum()),wet=int(y[labels==k].sum())) for k in range(len(spec["coef"]))]
            out[split][h]=summary
            if split!="selection":pooled[h].append((rows,pred,blocks))
    out["pooled"]={}
    for h,parts in pooled.items():
        rows=sum([r for r,p,b in parts],[])
        pred={k:np.concatenate([p[k] for r,p,b in parts]) for k in parts[0][1]}
        summary=g.evaluate(rows,pred,np.ones(len(rows),bool),obs)
        gains=g.gain_intervals([b for r,p,b in parts])
        summary.update(gain_vs_growth=gains["reference"],gain_vs_live=gains["climatology"])
        out["pooled"][h]=summary
    raw=HERE/"february-raw.csv.gz"
    if raw.exists():
        with gzip.open(raw,"rt") as stream:
            archive=[r for r in csv.DictReader(stream) if r["supported"]=="1" and r["y"]!=""]
        out["dense_february"]={}
        for h in (30,60):
            items=[r for r in archive if int(r["horizon"])==h]
            rows=[dict(scan=r["scan"],horizon=h,w=1,y=int(r["y"]),live=float(r["live"]),growth=float(r["growth"])) for r in items]
            sectors={r["scan"]:tuple(float(r[k]) for k in ("west","east","core")) for r in items}
            spec=lock[h]
            q=prediction(rows,spec["family"],spec["coef"],sectors)
            out["dense_february"][h]=g.evaluate(rows,dict(growth=g.base(rows,"finalist"),live=g.base(rows,"reference"),challenger=q),np.ones(len(q),bool),obs)
    (HERE/"upstream-scores.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    for h in HORIZONS:
        print(h,lock[h],{s:[round(out[s][h]["gain_vs_"+k]["brier_skill"]*100,3) for k in ("growth","live")] for s in out if h in out[s]})

if __name__=="__main__":
    main()
