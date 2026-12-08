"""Evaluate conditional trajectory shrinkage when a back-traced flow component meets its fitted speed cap."""
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
import json
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from model import HERE, extract, intensity, trial
import features as projector

SPEED = {"half": .5, "slow": .75, "original": 1., "fast": 1.25}
ARMS = {"slow": ("slow",), "symmetric": ("slow","original","fast"),
        "slow_ensemble": ("half","slow","original")}
COLS = ("split","scan","capped",*SPEED)


def field(job):
    split,scan,paths = job
    cv2.setNumThreads(1)
    ins = [extract.read(path) for path in paths]
    masks = [m for m,_ in ins]
    flow = projector._flow(masks[-3:])
    error = projector._recent_error(masks)
    Y,X = extract.Y,extract.X

    def projection(scale):
        with patch.object(projector,"_flow",return_value=flow*scale), patch.object(projector,"_recent_error",return_value=error):
            return projector.features(ins,[5])

    full = projection(1.)
    cap = max(abs(float(full[k][0,Y,X])) for k in ("vx","vy")) >= 10.-1e-5
    orig = float(full["combined"][0,Y,X])
    values = [float(projection(scale)["combined"][0,Y,X]) if cap and scale!=1 else orig for scale in SPEED.values()]
    return split,scan,int(cap),*values


def collect():
    files = extract.index_images((*extract.RADAR_FOLDERS,*extract.ENRICHED,extract.POINT/"cache/radar"))
    jobs = [(split,scan,[files[s] for s in extract.input_stamps(scan)]) for split in extract.DEFAULT
            for scan in json.loads((extract.POINT/f"{split}-supported.json").read_text())]
    dest=HERE/"work"/"motion.tmp.gz"
    dest.parent.mkdir(exist_ok=True)
    with ProcessPoolExecutor(5) as pool, gzip.open(dest,"wt",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(COLS)
        writer.writerows(pool.map(field,jobs,chunksize=12))
    dest.replace(HERE/"motion-features.csv.gz")


def predictions(rows,variants,members):
    baseline=intensity.base(rows,"finalist")
    branches=[]
    for name in members:
        alt=[dict(r,growth=float(v[name])) for r,v in zip(rows,variants,strict=True)]
        branches.append(intensity.base(alt,"finalist"))
    return np.where([v["capped"]=="1" for v in variants],np.mean(branches,axis=0),baseline)


def fit(rows,delta):
    w=np.array([r["w"] for r in rows])
    y=np.array([r["y"] for r in rows])
    p=intensity.base(rows,"finalist")
    denom=np.sum(w*delta**2)
    return float(np.clip(np.sum(w*delta*(y-p))/denom,0.,1.)) if denom else 0.


def run():
    if not (HERE/"motion-features.csv.gz").exists():
        collect()
    with gzip.open(HERE/"motion-features.csv.gz","rt") as f:
        variants={(r["split"],r["scan"]):r for r in csv.DictReader(f)}
    def panel(split):
        rows=[r for r in trial.load(split) if r["horizon"]==15]
        v=[variants[split,r["scan"]] for r in rows]
        np.testing.assert_allclose([float(a["original"]) for a in v],[r["growth"] for r in rows],atol=2e-7)
        base=intensity.base(rows,"finalist")
        delta={model:predictions(rows,v,arms)-base for model,arms in ARMS.items()}
        cap=[i for i,x in enumerate(v) if x["capped"]=="1"]
        return rows,base,delta,dict(n=len(cap),wet=sum(rows[i]["y"] for i in cap),total=len(rows))
    a,p,da,ac=panel("train_old")
    b,q,db,bc=panel("train")
    alpha={arm:fit(a,da[arm]) for arm in ARMS}
    dev={arm:intensity.score(b,q+db[arm]*alpha[arm]) for arm in ARMS}
    winner=min(dev,key=dev.__getitem__)
    final=fit(a+b,np.r_[da[winner],db[winner]])
    lock=dict(winner=winner,alpha=final,dev_alpha=alpha,dev_brier=dev,growth_dev=intensity.score(b,q),
              capped_dev=[ac,bc],members=ARMS[winner],epsilon=1e-5)
    path=HERE/"motion-lock.json"
    if path.exists() and json.loads(path.read_text())!=json.loads(json.dumps(lock)):
        raise ValueError("Changed motion lock")
    path.write_text(json.dumps(lock,indent=2)+"\n")
    rows,base,delta,counts=panel("selection")
    ps=dict(growth=base,live=intensity.base(rows,"reference"),challenger=base+final*delta[winner])
    report=trial.evaluate(rows,ps,np.ones(len(rows),dtype=bool),trial.load_minutes(extract.POINT/"cache/gauge"))
    report["unshrunk_diagnostics"] = {
        "development":{arm:intensity.score(b,q+db[arm]) for arm in ARMS},
        "selection_frozen_damped_only":intensity.score(rows,base+delta[winner]),
        "selection_damped_changed":int(np.sum(abs(delta[winner])>1e-8)),
    }
    report["capped"]=counts
    report["changed"]=int(np.sum(abs(ps["challenger"]-base)>1e-8))
    (HERE/"motion-scores.json").write_text(json.dumps(report,indent=2)+"\n")
    print(lock,counts,report["gain_vs_growth"],report["gain_vs_live"])


if __name__=="__main__":
    run()
