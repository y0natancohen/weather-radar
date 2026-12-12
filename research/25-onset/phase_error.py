"""Infer signed storm timing error from an already-observed radar transition."""
from concurrent.futures import ThreadPoolExecutor
import csv
import gzip
import json
from pathlib import Path
import sys

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
R = HERE.parent
sys.path[:0] = [str(R/"10-intensity"), str(R/"11-gauge")]
import extract
import trial as g
from evaluate import velocity

POINT = R/"07-point"
X, Y = int(extract.GRID[extract.X]), int(extract.GRID[extract.Y])
ARMS = ("unit", "confidence", "separate")


def phase(paths):
    # The first pair estimates movement; the next ten minutes independently test that trajectory.
    first, source, observed = [extract.read(p)[0] for p in (paths[0],paths[1],paths[3])]
    area = np.s_[Y-50:Y+51, X-50:X+51]
    dx, dy = velocity(first[area], source[area])
    if (dx,dy) == (0,0):
        return 0, 0.
    offsets = np.s_[Y-20:Y+21, X-35:X+21]
    truth = cv2.GaussianBlur(observed.astype(np.float32),(0,0),2)[offsets]
    source = cv2.GaussianBlur(source.astype(np.float32),(0,0),2)
    losses = []
    for steps in (1,2,3):
        xx,yy = X-steps*dx,Y-steps*dy
        field = source[yy-20:yy+21,xx-35:xx+21]
        if truth.shape != field.shape:
            raise ValueError("Insufficient radar margin")
        losses.append(float(np.mean((field-truth)**2)))
    best = int(np.argmin(losses))
    if losses[best] >= losses[1]:
        return 0, 0.
    return best-1, 1-losses[best]/losses[1]


def panel(split, files, obs):
    weights = json.loads((POINT/f"{split}-design.json").read_text())["weights"]
    series = {}
    with gzip.open(POINT/f"{split}-features.csv.gz","rt") as stream:
        for r in csv.DictReader(stream):
            lead = int(r["scan_lead"])
            if lead in (20,25,35):
                series.setdefault(r["scan"], {})[lead] = r
    scans = sorted(series)
    jobs = [[files[t] for t in extract.input_stamps(s)] for s in scans]
    with ThreadPoolExecutor(max_workers=4) as pool:
        gates = list(pool.map(phase,jobs))
    rows = []
    for s,(sign,conf) in zip(scans,gates,strict=True):
        r = series[s][25]
        rows.append(dict(scan=s,y=int(obs[g.issue_time(s)+15*g.MINUTE]>0),w=weights[s],horizon=15,
                         live=float(r["live"]),growth=float(r["growth"]),sign=sign,conf=conf,
                         directed=float(series[s][{-1:20,0:25,1:35}[sign]]["growth"])))
    return rows


def design(rows):
    p = g.base(rows,"finalist")
    shifted = g.base([dict(r,growth=r["directed"]) for r in rows],"finalist")
    delta = shifted-p
    sign = np.array([r["sign"] for r in rows])
    # Available forecast leads are asymmetric. A fast field uses half the ten-minute advance.
    delta[sign>0] *= .5
    return p, dict(unit=delta[:,None], confidence=(delta*np.array([r["conf"] for r in rows]))[:,None],
                   separate=np.column_stack((delta*(sign<0),delta*(sign>0))))


def fit(rows, arm):
    p, arms = design(rows)
    x = arms[arm]
    w = np.array([r["w"] for r in rows],float)
    w /= w.sum()
    y = np.array([r["y"] for r in rows])
    return np.clip(x.T@(w*(y-p))/((x*x).T@w+.00003),0,1).tolist()


def predict(rows, arm, coef):
    p, arms = design(rows)
    return p + arms[arm]@coef


def dense(period, files):
    src = {"winter":"13-winter","january":"16-forward","february":"07-point","march":"16-forward"}[period]
    obs = g.load_minutes(cache=R/src/"cache/gauge")
    with gzip.open(R/f"21-long/{period}-raw.csv.gz","rt") as stream:
        raw = [r for r in csv.DictReader(stream) if r["horizon"]=="30" and r.get("supported","1")=="1"
               and r["y"]!="" and g.issue_time(r["scan"])+15*g.MINUTE in obs]
    rows, jobs, active = [], [], []
    for r in raw:
        scan = r["scan"]
        low, mid, high = (float(r[f"growth{lead}"]) for lead in (20,25,35))
        rows.append(dict(scan=scan, horizon=15, y=int(obs[g.issue_time(scan)+15*g.MINUTE]>0), w=1,
                         growth=mid, live=float(r["live25"]), sign=0, conf=0., directed=mid))
        if low!=mid or high!=mid:
            jobs.append([files[t] for t in extract.input_stamps(scan)])
            active.append((len(rows)-1,low,mid,high))
    with ThreadPoolExecutor(max_workers=4) as pool:
        for (idx,low,mid,high),(sign,conf) in zip(active,pool.map(phase,jobs),strict=True):
            rows[idx].update(sign=sign,conf=conf,directed=(low,mid,high)[sign+1])
    return rows,obs,len(active)


def score(panel,obs,lock):
    p = g.base(panel,"finalist")
    q = predict(panel,lock["winner"],lock["weight"])
    v = g.evaluate(panel,dict(challenger=q,growth=p,live=g.base(panel,"reference")), np.ones(len(p),bool),obs)
    v["gates"] = {str(k):sum(r["sign"]==k for r in panel) for k in (-1,0,1)}
    v["changed"] = int(np.sum(np.abs(q-p)>.001))
    return v


def main():
    cv2.setNumThreads(1)
    files = extract.index_images((*extract.RADAR_FOLDERS,*extract.ENRICHED,POINT/"cache/radar"))
    obs = g.load_minutes(POINT/"cache/gauge")
    old,recent = [panel(s,files,obs) for s in ("train_old","train")]
    dev_scores = {k:g.brier(recent,predict(recent,k,fit(old,k))) for k in ARMS}
    winner = min(dev_scores,key=dev_scores.__getitem__)
    lock = dict(winner=winner,weight=fit(old+recent,winner),development=dev_scores,
                baseline=g.brier(recent,g.base(recent,"finalist")))
    dest = HERE/"phase-lock.json"
    if dest.exists() and json.loads(dest.read_text()) != lock:
        raise ValueError("Frozen model differed")
    dest.write_text(json.dumps(lock,indent=2)+"\n")
    out = {}
    for s in ("selection","february","november"):
        rows = panel(s,files,obs)
        out[s] = score(rows,obs,lock)
    all_files = extract.index_images((*extract.RADAR_FOLDERS,*extract.ENRICHED,POINT/"cache/radar",
                                      POINT/"cache/replication/radar",POINT/"cache/calendar",*sorted(R.glob("*/cache/radar")),
                                      R/"20-revisions/work/feb-cache",R/"20-revisions/work/supplement"))
    for period in ("winter","january","february","march"):
        rows, truth, nonconstant = dense(period,all_files)
        out["dense_"+period] = score(rows,truth,lock)
        out["dense_"+period]["nonconstant_paths"] = nonconstant
    (HERE/"phase-scores.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
