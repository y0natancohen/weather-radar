"""Cache per-origin causal radar features and separately named verifying observations.

live, combined, blur1, blur2, blur6, rank, persistence, correction, speed,
vx, vy, current: [lead,y,x] float32. blurN smooths the current backtracked
mask, rank is the sigma-2 smoothed backtracked ordinal echo strength (0..16),
persistence is the prior mask backtracked one further scan and smoothed with
sigma 2, correction is the advected recent residual with its lead decay, and
velocity is radar pixels per five minutes. All derive solely from four inputs.
past: [-15,-10,-5,0,y,x] as four fixed-grid binary uint8 frames.
truth: [lead,y,x] verifying uint8 frames, to use only for scoring/diagnosis.
minutes and cutoff define lead metadata. Files are named YYYYMMDDHHMM.npz.
"""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
sys.path.insert(0, str(ROOT))
from combined_growth import HALO, fields as combined_fields
from models import GRID, GX, GY, cv2, image_fields
from prepare import DATA, LEADS
from round2_variants import _flow, _recent_error, _sample

FROZEN = json.loads((ROOT/"04-combination"/"freeze.json").read_text())["finalist"]
PARAM = np.asarray([s.split(":") for s in FROZEN.split("|")], float)
HISTORY = (-3, -2, -1, 0)


def at(origin, steps):
    return [(origin + timedelta(minutes=5 * step)).strftime("%Y%m%d%H%M") for step in steps]


def features(inputs, leads):
    masks = [a for a, _ in inputs]
    flow = _flow(masks[-3:])
    residual = _recent_error(masks)
    grid = np.arange(GRID[0]-HALO, GRID[-1]+HALO+1, dtype=np.float32)
    x, y = np.meshgrid(grid, grid)
    rows = []
    for step in range(1, max(leads)+1):
        dx, dy = [_sample(v,x,y) for v in flow]
        x -= dx
        y -= dy
        if step not in leads:
            continue
        vx, vy = [_sample(v,x,y) for v in flow]
        current = _sample(masks[-1].astype(np.float32),x,y)
        def crop(a):
            return a[HALO:-HALO,HALO:-HALO]
        def blur(a,r):
            return crop(cv2.GaussianBlur(a,(0,0),r))
        live = blur(current,2)
        gain,width,cutoff = [np.interp(step, LEADS, series) for series in PARAM.T]
        correction = crop(_sample(residual,x,y)) * 2**(-(step-1)/3)
        base = live if width == 2 else blur(current,width)
        combined = np.clip(base + float(gain)*correction,0,1) if gain else base
        rows.append(dict(live=live, combined=combined, blur1=blur(current,1),
                         blur2=live, blur6=blur(current,6), current=crop(current),
                         rank=blur(_sample(inputs[-1][1],x,y),2),
                         persistence=blur(_sample(masks[-2].astype(np.float32),x-vx,y-vy),2),
                         speed=crop(np.hypot(vx,vy)), vx=crop(vx), vy=crop(vy),
                         correction=correction, cutoff=cutoff))
    return {key:np.asarray([row[key] for row in rows],dtype=np.float32) for key in rows[0]}


def build_origin(job):
    origin, folder, destination, leads, verify = job
    cv2.setNumThreads(1)
    key = origin.strftime("%Y%m%d%H%M")
    path = destination/(key+".npz")
    names = at(origin,HISTORY+leads)
    inputs = [image_fields(folder/(s+".png")) for s in names[:4]]
    data = features(inputs,leads)
    if verify and leads == LEADS:
        for _,i,p,decision in combined_fields(inputs,[FROZEN]):
            np.testing.assert_allclose(data["combined"][i],p,rtol=1e-7,atol=1e-7)
            np.testing.assert_array_equal(data["combined"][i]>=data["cutoff"][i],decision)
    data["past"] = np.stack([a[GY,GX] for a,_ in inputs])
    data["minutes"] = np.array(leads)*5
    data["truth"] = np.stack([image_fields(folder/(s+".png"))[0][GY,GX] for s in names[4:]])
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp,**data)
    tmp.replace(path)
    return key


def load(split, stamp):
    with np.load(OUT/"cache"/split/(stamp+".npz")) as src:
        return {k:src[k] for k in src}


def run(split,manifest,folder,supplement):
    dest = OUT/"cache"/split
    dest.mkdir(exist_ok=True,parents=True)
    leads = LEADS
    if split in ("dev","selection"):
        name = "01-footprint.json" if split == "dev" else "03-selection.json"
        reference = json.loads((ROOT/"02-results"/name).read_text())
        dates = [datetime.fromisoformat(s) for s in reference["meta"]["accepted"]]
        folder = DATA
    else:
        frozen = json.loads(manifest.read_text())
        if split.startswith("warning"):
            extra = json.loads(supplement.read_text())
            leads = {"warning": (4,5), "warning20": (4,), "warning25": (5,)}[split]
            positions = [step - 4 for step in leads]
            accepted = [
                stamp for stamp, keys in frozen["origins"].items()
                if all(frozen["frames"][k]["status"] == "ok" for k in keys[:4])
                and all(extra["frames"][extra["origins"][stamp][i]]["status"] == "ok" for i in positions)
            ]
            labels = {**frozen["frames"],**extra["frames"]}
        else:
            accepted, labels = frozen["usable"], frozen["frames"]
        dates = [datetime.strptime(k,"%Y%m%d%H%M") for k in accepted]
        for key in {s for t in dates for s in at(t,HISTORY+leads)}:
            if hashlib.sha256((folder/(key+".png")).read_bytes()).hexdigest()!=labels[key]["sha256"]:
                raise ValueError("Frozen image hash mismatch: "+key)
    jobs = [(t,folder,dest,leads,i%31==0) for i,t in enumerate(dates)]
    with ProcessPoolExecutor(4) as pool:
        keys = list(pool.map(build_origin,jobs,chunksize=4))
    (dest/"index.json").write_text(json.dumps(keys))
    print(split,len(keys),flush=True)


if __name__ == "__main__":
    p=ArgumentParser()
    p.add_argument("split",choices=("dev","selection","blind","warning","warning20","warning25"))
    p.add_argument("--manifest",type=Path)
    p.add_argument("--folder",type=Path)
    p.add_argument("--supplement",type=Path)
    args=p.parse_args()
    run(args.split,args.manifest,args.folder,args.supplement)
