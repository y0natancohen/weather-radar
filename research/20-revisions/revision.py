"""Combine rain probabilities for the same physical minute from two radar issues."""
from concurrent.futures import ProcessPoolExecutor
import csv
from datetime import datetime
import gzip
import json
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
RESEARCH=HERE.parent
sys.path[:0]=[str(RESEARCH/"11-gauge"),str(RESEARCH/"07-point")]
import trial
from predictors import ENRICHED, RADAR_FOLDERS, X, Y, cv2, features, index_images, input_stamps, radar_image
from panels import PERIODS
POINT=RESEARCH/"07-point"
ARMS=("fresh","convex","directional","momentum")


def compute(job):
    stamp,paths=job
    cv2.setNumThreads(1)
    fields=[radar_image(path) for path in paths]
    if any(f is None for f in fields):
        return stamp,None
    if not any(np.any(m) for m,_ in fields):
        return stamp,0.
    return stamp,float(features(fields,(8,))["combined"][0,Y,X])


def inputs(split,obs,files):
    weights=json.loads((POINT/f"{split}-design.json").read_text())["weights"]
    with gzip.open(POINT/f"{split}-features.csv.gz","rt") as stream:
        raw=list(csv.DictReader(stream))
    at30={r["scan"]:float(r["growth"]) for r in raw if r["scan_lead"]=="40"}
    rows=[]
    for r in raw:
        if r["scan_lead"]!="25":
            continue
        target=trial.issue_time(r["scan"])+15*trial.MINUTE
        previous=(target-40*trial.MINUTE).astimezone(trial.ZONE).strftime("%Y%m%d%H%M")
        if trial.issue_time(previous)+30*trial.MINUTE!=target:
            raise ValueError("Previous forecast target differs")
        rows.append(dict(scan=r["scan"],prior=previous,horizon=15,
                         growth=float(r["growth"]),live=float(r["live"]),w=weights[r["scan"]],y=int(obs[target]>0)))
    start=datetime.fromisoformat(PERIODS[split][0]).strftime("%Y%m%d%H%M")
    valid={r["prior"] for r in rows if input_stamps(r["prior"]) and input_stamps(r["prior"])[0]>=start}
    missing=valid-at30.keys()
    jobs=[(s,[files[t] for t in input_stamps(s)]) for s in sorted(missing) if all(t in files for t in input_stamps(s))]
    with ProcessPoolExecutor(5) as pool:
        at30.update(pool.map(compute,jobs,chunksize=8))
    p=trial.base(rows,"finalist")
    pairs=np.array([r["prior"] in valid and at30.get(r["prior"]) is not None for r in rows])
    old=p.copy()
    old[pairs]=trial.base([dict(growth=at30[r["prior"]],horizon=30) for r,ok in zip(rows,pairs) if ok],"finalist")
    return rows,p,old,pairs


def parameters(name,p,older,rows):
    y=np.array([r["y"] for r in rows]); w=np.array([r["w"] for r in rows])
    d=older-p
    masks=[d>0,d<0] if name in ("directional","momentum") else [d!=0]
    limits=(-.5,1.) if name=="momentum" else (0.,1.)
    out=[]
    for use in masks:
        v=d[use]; weight=w[use]
        den=weight@(v*v)
        out.append(0. if not den or name=="fresh" else float(np.clip((weight*v)@(y[use]-p[use])/den,*limits)))
    return out


def apply(p,old,coeff):
    d=old-p
    a=coeff[0] if len(coeff)==1 else np.where(d>0,coeff[0],coeff[1])
    return np.clip(p+a*d,1e-6,1-1e-6)


def score(data,coeff,obs):
    rows,p,old,paired=data
    q=apply(p,old,coeff)
    out=trial.evaluate(rows,dict(growth=p,live=trial.base(rows,"reference"),challenger=q),paired,obs)
    y=np.array([r["y"] for r in rows]); w=np.array([r["w"] for r in rows])
    out["groups"]={}
    for name,mask in [("prior_present",paired),("fresh_increased",paired&(p>old)),("fresh_decreased",paired&(p<old)),("unchanged_or_no_prior",~paired|(abs(p-old)<1e-12))]:
        out["groups"][name]=dict(n=int(mask.sum()),wet=int(y[mask].sum()),weighted_loss_gain=float((w[mask]@(((p-y)**2-(q-y)**2)[mask]))/w.sum()) )
    return out


def run():
    # Auxiliary radar archives contain raw dated frames, without labels; use them for missing old scans.
    dirs=[*RADAR_FOLDERS,*ENRICHED,POINT/"cache/radar",POINT/"cache/replication/radar"]
    dirs.extend(sorted(RESEARCH.glob("*/cache/radar")))
    files=index_images(dirs)
    obs=trial.load_minutes(POINT/"cache/gauge")
    old=inputs("train_old",obs,files); recent=inputs("train",obs,files)
    weights={m:parameters(m,old[1],old[2],old[0]) for m in ARMS}
    dev={m:trial.brier(recent[0],apply(recent[1],recent[2],weights[m])) for m in ARMS}
    winner=min(dev,key=dev.__getitem__)
    final=parameters(winner,np.r_[old[1],recent[1]],np.r_[old[2],recent[2]],old[0]+recent[0])
    lock=dict(winner=winner,coeff=final,dev=dev,older_fit=weights,
              development_coverage=[dict(n=len(v[0]),paired=int(v[3].sum())) for v in (old,recent)])
    lockfile=HERE/"revision-lock.json"
    if lockfile.exists() and json.loads(lockfile.read_text())!=lock:
        raise ValueError("Revision lock changed")
    lockfile.write_text(json.dumps(lock,indent=2)+"\n")
    out={"selection":score(inputs("selection",obs,files),final,obs)}
    if out["selection"]["gain_vs_growth"]["brier_gain"]>1e-15:
        for split in ("february","november"):
            out[split]=score(inputs(split,obs,files),final,obs)
    (HERE/"revision-scores.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    print(lock,[(k,v["gain_vs_growth"]["brier_skill"],v["groups"]["prior_present"]) for k,v in out.items()])


if __name__=="__main__":
    run()
