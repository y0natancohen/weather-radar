"""Build causal Coast gauge/radar rows and expanding-window training predictions."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import softmax

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "44-spatial"))
import compare as spatial
from rain import EAST, NORTH, SOUTH, WEST

FIELDS = spatial.fields
LEADS = spatial.LEADS
CORE = ("core_growth", "core_coverage", "core_nearby", "core_gauge15", "core_gauge60",
        "core_gauge_age", "core_gauge_missing")
LOCAL = tuple(f"local_{stat}{minutes}" for minutes in (5, 15, 30) for stat in ("peak", "wetcount"))
PATH = ("path_rank", "path_previous_coverage", "path_coverage_change", "path_rank_trend",
        "path_rank_peak", "motion_x", "motion_y", "motion_east_ms", "motion_north_ms")
NAMES = (*CORE, *LOCAL, "local_recent_radar", "local_recent_path", *PATH)
RADIANS = np.pi / 180
PIXEL_EAST = (EAST-WEST) * 111195 * np.cos(spatial.COAST[0]*RADIANS) / 940
PIXEL_NORTH = (np.arcsinh(np.tan(NORTH*RADIANS)) - np.arcsinh(np.tan(SOUTH*RADIANS))) * 6371000*np.cos(spatial.COAST[0]*RADIANS)/940


def spatial_row(job):
    issue, paths = job
    center = FIELDS.radar.p.CENTER
    frames = [FIELDS.frame_at(path, center) for path in paths]
    if any(frame is None for frame in frames):
        return issue, None
    if not any(mask.any() for mask, _ in frames):
        return issue, np.zeros((len(LEADS), 3+len(PATH)))
    f = FIELDS.radar.p.features(frames, FIELDS.STEPS)
    cx, cy = FIELDS.station_pixel(*spatial.COAST)
    x = cx - center[0] + FIELDS.radar.p.HALF_SCORE
    y = cy - center[1] + FIELDS.radar.p.HALF_SCORE
    half = frames[-1][0].shape[0]//2
    rows = []
    for i, steps in enumerate(FIELDS.STEPS):
        growth = f["combined"][i]
        rank, live, previous, vx, vy = (f[k][i,y,x].item() for k in ("rank","live","persistence","vx","vy"))
        # Along-path intensity history uses the local flow as a constant-velocity approximation.
        ranks = []
        for j, (_, intensity) in enumerate(frames):
            lag = steps + 3-j
            col, row = round(cx-center[0]+half-vx*lag), round(cy-center[1]+half-vy*lag)
            if 1 <= min(row, col) and row+1 < intensity.shape[0] and col+1 < intensity.shape[1]:
                ranks.append(float(intensity[row-1:row+2,col-1:col+2].mean()))
            else:
                ranks.append(np.nan)
        rows.append((growth[y,x], live, growth[y-2:y+3,x-2:x+3].max(),
                     rank, previous, live-previous, ranks[-1]-ranks[0], max(ranks) if np.isfinite(ranks).all() else np.nan,
                     vx, vy, vx*PIXEL_EAST/300, -vy*PIXEL_NORTH/300))
    return issue, rows


def radar_cache(issues, cache):
    images = FIELDS.archive()
    # Persist complete chunks so expensive four-scan optical flow can resume after interruption.
    for chunk in np.array_split(issues, max(1, (len(issues)+999)//1000)):
        path = cache / f"coast-{chunk[0]}-{chunk[-1]}-{len(chunk)}.npz"
        if path.exists():
            continue
        jobs = []
        for issue in chunk:
            stamps = [FIELDS.stamp(issue-age) for age in (25,20,15,10)]
            if all(k in images for k in stamps):
                jobs.append((int(issue), [images[k] for k in stamps]))
        times, values = [], []
        with ProcessPoolExecutor(max_workers=8, initializer=FIELDS.radar.single_thread) as pool:
            for issue, rows in pool.map(spatial_row, jobs, chunksize=32):
                if rows is not None:
                    times.append(issue)
                    values.append(rows)
        tmp=path.with_suffix('.tmp.npz')
        np.savez_compressed(tmp, issue=times, values=np.asarray(values).reshape(-1,3,3+len(PATH)))
        tmp.replace(path)
        print("Raw scans", int(chunk[-1]), len(times), flush=True)
    by_issue = {}
    for chunk in np.array_split(issues, max(1, (len(issues)+999)//1000)):
        path = cache / f"coast-{chunk[0]}-{chunk[-1]}-{len(chunk)}.npz"
        with np.load(path) as data:
            by_issue.update(zip(data["issue"],data["values"],strict=True))
    return by_issue


def expanding_predictions(rows,h):
    x,y,t = (rows[k] for k in ("x","y","t"))
    p = np.full((len(y),5),np.nan)
    bounds = ["2025-01-01", "2025-02-01", "2025-03-01", "2025-04-01", "2025-11-01","2025-12-01","2025-12-29"]
    for a,b in zip(bounds,bounds[1:]):
        lo,hi=map(spatial.midnight,(a,b))
        # The seven-day embargo keeps training targets away from storms at the next block boundary.
        older=t+5<lo-7*1440
        use=(t-h-79>=lo)&(t+5<hi)
        if not use.any():
            continue
        predictions=[]
        for name in ("nonlinear","interaction"):
            design=spatial.trials.features(x,h,name)
            mu,sd,coef=spatial.trials.fit(design[older],y[older])
            predictions.append(softmax((design[use]-mu)/sd@coef[1:]+coef[0],axis=1))
        p[use]=(predictions[0]+predictions[1])/2
    return p


def build(output,cache,only_core=False):
    panels=spatial.trials.data(spatial.labels,spatial.OFFSETS)
    mm,start,storm=spatial.trials.dataset.study.gauge_inputs()
    phase44=json.loads((HERE.parent/"44-spatial"/"lock.json").read_text())["fits"]
    issues=np.unique(np.concatenate([v["t"]-h for dd in panels.values() for h,v in dd.items()]))
    np.save(cache/"issues.npy",issues*60)
    raw={} if only_core else radar_cache(issues,cache)
    data={k:[] for k in ("issue","lead","split","y","active","reference","strength","X","prev_y","storm")}
    @lru_cache(maxsize=None)
    def local(issue):
        end=issue-20-start
        if end<29 or end>=len(mm):
            return [np.nan]*6
        v=[]
        for minutes in (5,15,30):
            a=mm[end-minutes+1:end+1]
            v.extend([float(a.max()),np.count_nonzero(a)] if np.isfinite(a).all() else [np.nan,np.nan])
        return v
    for split, dd in panels.items():
        for i,h in enumerate(LEADS):
            d=dd[h]
            t,x,y=d["t"],d["x"],d["y"]
            issue=t-h
            probs=expanding_predictions(d,h) if split=="train" else spatial.base_probs(x,h)[1]
            mask=np.isfinite(probs).all(1)
            if split in spatial.DATES:
                lo,hi=map(spatial.midnight,spatial.DATES[split])
                mask &= (issue-79>=lo)&(t+5<hi)
            t,x,y,issue,probs=t[mask],x[mask],y[mask],issue[mask],probs[mask]
            r=np.full((len(t),len(PATH)),np.nan)
            for j,clock in enumerate(issue):
                if clock in raw:
                    np.testing.assert_allclose(raw[clock][i,:3],x[j,:3],atol=2e-5)
                    r[j]=raw[clock][i,3:]
            loc=np.array([local(s) for s in issue])
            gauge_interactions=np.column_stack([loc[:,0]*x[:,0],loc[:,0]*(x[:,1]-x[:,0])])
            X=np.column_stack([x,loc,gauge_interactions,r])
            # The phase 44 strength correction was fitted on training dates; use it as an evaluation comparator only.
            strength=np.full_like(probs,np.nan)
            if split!="train":
                usable=np.isfinite(r[:,0])
                strength[usable]=softmax(np.log(probs[usable])+r[usable,:1]@np.asarray(phase44[str(h)]["strength"]),axis=1)
            ids=np.array([max((storm.get(int(m),0) for m in target+spatial.OFFSETS),default=0) for target in t])
            for key,val in dict(issue=issue*60,lead=np.full(len(t),h),split=np.repeat(split,len(t)),y=y,
                active=d["active"][mask],reference=probs,strength=strength,X=X,prev_y=d["prev"][mask],storm=ids).items():
                data[key].append(val)
    result={k:np.concatenate(v) for k,v in data.items()}
    clocks=result["issue"]
    if np.any(clocks%300) or len(np.unique(clocks*100+result["lead"]))!=len(clocks):
        raise ValueError("Forecast clocks must be aligned and unique at each lead")
    if not np.array_equal(result["storm"]>0,result["y"]>0):
        raise ValueError("Wet verification windows must match measured storm membership")
    probabilities=result["reference"]
    if np.any(probabilities<0) or not np.allclose(probabilities.sum(axis=1),1):
        raise ValueError("Invalid reference class probabilities")
    tmp=output.with_suffix(".tmp.npz")
    np.savez_compressed(tmp,**result,names=NAMES)
    tmp.replace(output)
    for k in panels:
        sel=result['split']==k
        print(k,int(sel.sum()),int(np.isfinite(result['X'][sel,-1]).sum()),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=Path("/tmp/weather46-base.npz"))
    p.add_argument("--cache",type=Path,default=Path("/tmp/weather46-raw"))
    p.add_argument("--only-core",action="store_true")
    args=p.parse_args()
    args.cache.mkdir(parents=True,exist_ok=True)
    build(args.output,args.cache,args.only_core)
