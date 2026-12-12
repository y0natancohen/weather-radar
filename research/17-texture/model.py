"""Test echo texture, storm edges and short-term field coherence at a single advected point."""
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
import json
from pathlib import Path
import sys

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
sys.path[:0] = [str(RESEARCH/"10-intensity"),str(RESEARCH/"11-gauge")]
import extract
import score as intensity
import trial

ARMS = {
    "contrast": ("contrast",),
    "roughness": ("rough", "edge"),
    "coherence": ("persist", "lost", "gained"),
    "joint": ("contrast", "rough", "edge", "persist", "lost", "gained"),
}
COLUMNS = ("split", "scan", "live", "contrast", "rough", "edge", "persist", "lost", "gained")
OFF = np.arange(-12,13,dtype=np.float32)
XX, YY = np.meshgrid(float(extract.GRID[extract.X])+OFF,float(extract.GRID[extract.Y])+OFF)
DX, DY = np.meshgrid(OFF,OFF)
CORE = DX*DX+DY*DY <= 4**2
RING = (DX*DX+DY*DY >= 8**2) & (DX*DX+DY*DY <= 12**2)


def one(job):
    split, scan, paths = job
    cv2.setNumThreads(1)
    masks = [extract.read(p)[0] for p in paths]
    x0,y0=int(XX[12,12]),int(YY[12,12])
    area=np.s_[y0-75:y0+76,x0-75:x0+76]
    if not any(m[area].any() for m in masks[-2:]):
        return (split,scan,*(0. for _ in COLUMNS[2:]))
    vx,vy=extract._flow(masks)
    x,y=XX.copy(),YY.copy()
    for step in range(6):
        if step==5:
            now=extract._sample(masks[-1].astype(np.float32),x,y)
        dx,dy=extract._sample(vx,x,y),extract._sample(vy,x,y)
        x-=dx
        y-=dy
    prior=extract._sample(masks[-2].astype(np.float32),x,y)
    core=now[CORE]
    rough=np.sqrt(np.var(core))
    edges=cv2.morphologyEx(now,cv2.MORPH_GRADIENT,np.ones((3,3),np.uint8))
    return (split, scan,float(cv2.GaussianBlur(now,(0,0),2)[12,12]),
            float(core.mean()-now[RING].mean()),float(rough),float(edges[CORE].mean()),
            float(np.minimum(core,prior[CORE]).mean()),
            float(np.maximum(prior[CORE]-core,0).mean()),float(np.maximum(core-prior[CORE],0).mean()))


def features():
    files=extract.index_images((*extract.RADAR_FOLDERS,*extract.ENRICHED,extract.POINT/"cache/radar"))
    jobs=[(split,scan,[files[t] for t in extract.input_stamps(scan)[-3:]]) for split in extract.DEFAULT
          for scan in json.loads((extract.POINT/f"{split}-supported.json").read_text())]
    temp = HERE/"work"/"features.tmp.gz"
    temp.parent.mkdir(exist_ok=True)
    with ProcessPoolExecutor(5) as pool, gzip.open(temp,"wt",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(COLUMNS)
        writer.writerows(pool.map(one,jobs,chunksize=12))
    temp.replace(HERE/"features.csv.gz")


def main():
    if not (HERE/"features.csv.gz").exists():
        features()
    old_features=intensity.read_features()
    with gzip.open(HERE/"features.csv.gz","rt") as f:
        data={(r["split"],r["scan"]):{k:float(r[k]) for k in COLUMNS[2:]} for r in csv.DictReader(f)}
    if set(data)!=set(old_features):
        raise ValueError("Texture coverage differs from original panel")
    np.testing.assert_allclose([v["live"] for v in data.values()],[old_features[k]["live"] for k in data],atol=2e-6)
    def rows(split):
        return [dict(r,**{k:data[split,r["scan"]][k] for k in COLUMNS[3:]})
                for r in intensity.load(split,old_features)]
    old,recent=rows("train_old"),rows("train")
    scores={}
    for name,cols in ARMS.items():
        model=intensity.fit(old,cols)
        scores[name]=intensity.score(recent,intensity.predict(recent,model))
    best=min(scores,key=scores.__getitem__)
    model=intensity.fit(old+recent,ARMS[best])
    model["columns"]=list(model["columns"])
    lock=dict(family=best,model=model,dev=scores,
              growth_dev=intensity.score(recent,intensity.base(recent,"finalist")),
              n=[len(old),len(recent)],age=10,horizon=15)
    p=HERE/"lock.json"
    if p.exists() and json.loads(p.read_text())!=lock:
        raise ValueError("Changed texture lock")
    p.write_text(json.dumps(lock,indent=2)+"\n")
    selection=rows("selection")
    estimates=dict(challenger=intensity.predict(selection,model),growth=intensity.base(selection,"finalist"),
                   live=intensity.base(selection,"reference"))
    obs=trial.load_minutes(extract.POINT/"cache/gauge")
    report=trial.evaluate(selection,estimates,np.ones(len(selection),dtype=bool),obs)
    (HERE/"scores.json").write_text(json.dumps(report,indent=2)+"\n")
    print(lock,report["gain_vs_growth"],report["gain_vs_live"],flush=True)


if __name__=="__main__":
    main()
