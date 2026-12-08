"""Estimate displacement uncertainty from overlapping consecutive three-scan motion fields."""
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
import json
from pathlib import Path
import sys

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"17-texture"))
from model import extract, intensity, trial
from features import PARAM, LEADS

OFFSET=np.arange(-16,17,dtype=np.float32)
XX,YY=np.meshgrid(extract.GRID[extract.X]+OFFSET,extract.GRID[extract.Y]+OFFSET)
XX,YY=XX.astype(np.float32),YY.astype(np.float32)
GAIN,WIDTH=[np.interp(5,LEADS,p) for p in PARAM.T[:2]]
COLS=("split","scan","latest","previous","mean_flow","stationary","displacement")
ARMS=("track_ensemble","averaged_velocity","uncertain_slow","uncertain_lower")


def project(mask,residual,flow):
    x,y=XX.copy(),YY.copy()
    for _ in range(5):
        dx,dy=[extract._sample(v,x,y) for v in flow]
        x-=dx
        y-=dy
    return probability_feature(mask,residual,x,y),np.array([x[16,16],y[16,16]])


def probability_feature(mask,residual,x,y):
    smooth=cv2.GaussianBlur(extract._sample(mask,x,y),(0,0),WIDTH)[16,16]
    correction=extract._sample(residual,x[16:17,16:17],y[16:17,16:17])[0,0]*2**(-4/3)
    return float(np.clip(smooth+float(GAIN)*correction,0,1))


def field(job):
    split,scan,paths=job
    cv2.setNumThreads(1)
    masks=[extract.read(p)[0] for p in paths]
    prev,latest=masks[-2:]
    x,y=int(XX[16,16]),int(YY[16,16])
    # Maximum 50-pixel displacement + smoothing and residual neighborhoods.
    if not any(m[y-80:y+81,x-80:x+81].any() for m in (prev,latest)):
        return split,scan,0,0,0,0,0
    current,prior=(extract._flow(s) for s in (masks[1:],masks[:-1]))
    yy,xx=np.indices(latest.shape,dtype=np.float32)
    mask=latest.astype(np.float32)
    residual=cv2.GaussianBlur(mask-extract._sample(prev.astype(np.float32),xx-prior[0],yy-prior[1]),(0,0),3)
    latest_score,a=project(mask,residual,current)
    prior_score,b=project(mask,residual,prior)
    avg_score,_=project(mask,residual,(current+prior)*.5)
    still=probability_feature(mask,residual,XX,YY)
    return split,scan,latest_score,prior_score,avg_score,still,float(np.linalg.norm(a-b))


def collect():
    files=extract.index_images((*extract.RADAR_FOLDERS,*extract.ENRICHED,extract.POINT/"cache/radar"))
    jobs=[(split,s,[files[t] for t in extract.input_stamps(s)]) for split in extract.DEFAULT
          for s in json.loads((extract.POINT/f"{split}-supported.json").read_text())]
    tmp=HERE/"work/motion.tmp.gz"
    tmp.parent.mkdir(exist_ok=True)
    with ProcessPoolExecutor(5) as pool,gzip.open(tmp,"wt",newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(COLS)
        writer.writerows(pool.map(field,jobs,chunksize=12))
    tmp.replace(HERE/"motion-features.csv.gz")


def panel(rows,features):
    data=[features[r["scan"]] for r in rows]
    np.testing.assert_allclose([f["latest"] for f in data],[r["growth"] for r in rows],atol=2e-7)
    p=intensity.base(rows,"finalist")
    def calibrated(column):
        return intensity.base([dict(r,growth=f[column]) for r,f in zip(rows,data,strict=True)],"finalist")
    prior=calibrated("previous")
    displacement=np.array([f["displacement"] for f in data])
    uncertain=displacement/(WIDTH+displacement)
    deltas=dict(track_ensemble=(prior-p)*.5,averaged_velocity=calibrated("mean_flow")-p,
                uncertain_slow=uncertain*(calibrated("stationary")-p),
                uncertain_lower=uncertain*(np.minimum(prior,p)-p))
    return p,deltas,displacement


def fit(rows,p,delta):
    w=np.array([r["w"] for r in rows])
    y=np.array([r["y"] for r in rows])
    denom=w@(delta**2)
    return float(np.clip((w*delta)@(y-p)/denom,0,1)) if denom else 0.


def main():
    if not (HERE/"motion-features.csv.gz").exists():
        collect()
    with gzip.open(HERE/"motion-features.csv.gz","rt") as stream:
        features={(v["split"],v["scan"]):{k:float(v[k]) for k in COLS[2:]} for v in csv.DictReader(stream)}
    def load(split):
        rows=[r for r in trial.load(split) if r["horizon"]==15]
        return rows,*panel(rows,{s:v for (g,s),v in features.items() if g==split})
    old,p,dold,_=load("train_old")
    recent,q,dnew,_=load("train")
    alpha={k:fit(old,p,dold[k]) for k in ARMS}
    dev={k:intensity.score(recent,q+alpha[k]*dnew[k]) for k in ARMS}
    arm=min(dev,key=dev.__getitem__)
    weight=fit(old+recent,np.r_[p,q],np.r_[dold[arm],dnew[arm]])
    lock=dict(family=arm,weight=weight,old_weights=alpha,development_brier=dev,development_growth=intensity.score(recent,q),
              old_n=len(old),recent_n=len(recent),width=WIDTH)
    path=HERE/"motion-lock.json"
    if path.exists() and json.loads(path.read_text())!=lock:raise ValueError("Frozen model differs")
    path.write_text(json.dumps(lock,indent=2)+"\n")
    rows,p,deltas,displacement=load("selection")
    ps=dict(growth=p,live=intensity.base(rows,"reference"),challenger=p+weight*deltas[arm])
    obs=trial.load_minutes(extract.POINT/"cache/gauge")
    result=trial.evaluate(rows,ps,np.ones(len(rows),bool),obs)
    result["displacement_groups"]={}
    y=np.array([r["y"] for r in rows]); w=np.array([r["w"] for r in rows])
    for group,mask in [("zero",displacement==0),("to_four",(displacement>0)&(displacement<=4)),("over_four",displacement>4)]:
        result["displacement_groups"][group]=dict(n=int(mask.sum()),wet=int(y[mask].sum()),
            observed=float(np.average(y[mask],weights=w[mask])),
            mean_p=float(np.average(ps["challenger"][mask],weights=w[mask])),
            brier_change=float(np.average(((ps["challenger"]-y)**2-(p-y)**2)[mask],weights=w[mask])))
    result["changed"]=int(np.count_nonzero(abs(ps["challenger"]-p)>1e-8))
    (HERE/"scores.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(lock,result["gain_vs_growth"],flush=True)

if __name__=="__main__":
    main()
