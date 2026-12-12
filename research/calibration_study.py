"""Reproduce independent-week reliability and alert comparisons for IMS echo scores."""
import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import isotonic_regression

from models import CENTRAL, GX, GY, UnsupportedFrame, fields, image_fields
from prepare import LEADS, ROOT, DATA, stamps
from round2_runner import schedule

OUT = ROOT / "03-calibration"
INC = "lk:2:0.35"
BINS = 20
WEIGHT = np.array([.6, .4])
ZONES = (CENTRAL, ~CENTRAL)


def origin(job):
    t, folder = job
    cv2.setNumThreads(1)
    paths = [folder / s.strftime("%Y%m%d%H%M.png") for s in stamps(t)]
    if any(not p.is_file() for p in paths):
        return t, None
    try:
        imgs = [image_fields(p) for p in paths]
    except UnsupportedFrame:
        return t, None
    out = np.zeros((5, 2, BINS, 6))
    for _, lead, p, pred in fields(imgs[:4], [INC]):
        i = LEADS.index(lead)
        y = imgs[4+i][0][GY,GX]
        for z, mask in enumerate(ZONES):
            v = p[mask].astype(float)
            truth = y[mask]
            b = np.minimum((v * BINS).astype(int), BINS-1)
            w = pred[mask]
            for k, values in enumerate([None, truth, v, (v-truth)**2, w, w*truth]):
                out[i,z,:,k] = np.bincount(b, weights=values, minlength=BINS)
    return t, out


def collect(start, folder, cadence):
    start = date.fromisoformat(start)
    times = schedule(start, cadence)
    days = np.zeros((28,5,2,BINS,6))
    accepted = np.zeros(28, dtype=int)
    with ProcessPoolExecutor(3) as pool:
        for t, arr in pool.map(origin, ((t,folder) for t in times), chunksize=3):
            if arr is not None:
                i = (t.date()-start).days
                days[i] += arr
                accepted[i] += 1
    return days, dict(accepted=accepted.tolist(), scheduled=len(times))


def curve(tab):
    n, wet = tab[:,:2].T
    seen = n > 0
    fit = isotonic_regression(wet[seen]/n[seen],weights=n[seen]).x
    return np.interp(np.arange(BINS), np.flatnonzero(seen), fit)


def calibrate(days):
    global_curves, spatial_curves = [], []
    for tab in days.sum(axis=0):
        shared = curve((tab * (WEIGHT / tab[:,:,0].sum(axis=1))[:,None,None]).sum(axis=0))
        global_curves.append([shared,shared])
        spatial_curves.append([(shared + curve(z))/2 for z in tab])
    return {"raw":None, "shared":np.array(global_curves), "two_zone":np.array(spatial_curves)}


def summarize(days, mapping):
    tab = days.sum(axis=0)
    n,y,raw_sum,raw_err,raw_pred,raw_hits = np.moveaxis(tab,-1,0)
    if mapping is None:
        err, pred, hits, scores = raw_err, raw_pred, raw_hits, raw_sum
    else:
        p = mapping
        err = n*p*p-2*y*p+y
        pred, hits, scores = n*(p>=.35),y*(p>=.35),n*p
    count = n.sum(axis=-1)
    brier = err.sum(axis=-1)/count
    # Aggregate by forecast probability bin after applying the mapping.
    reliability = np.empty((5,2))
    for i in range(5):
        for z in range(2):
            b = np.arange(BINS) if mapping is None else np.minimum((mapping[i,z]*BINS).astype(int),BINS-1)
            gaps = np.bincount(b, weights=scores[i,z]-y[i,z], minlength=BINS)
            reliability[i,z] = abs(gaps).sum()/count[i,z]
    totals = lambda x: x.sum(axis=-1)
    tp, fp, fn = totals(hits), totals(pred-hits), totals(y-hits)
    csi = tp/(tp+fp+fn)
    return dict(weighted_brier=brier@WEIGHT, weighted_reliability=reliability@WEIGHT,
                weighted_csi=csi@WEIGHT, central_brier=brier[:,0], outer_brier=brier[:,1],
                hits=tp, false_alarms=fp, misses=fn)


def compare(days, mappings):
    summaries = {name: {k:v.tolist() for k,v in summarize(days, m).items()} for name,m in mappings.items()}
    # Daily Brier sums retain paired storm-day dependence under resampling.
    n,y,_,err,_,_ = np.moveaxis(days,-1,0)
    rng = np.random.default_rng(42)
    blocks = rng.integers(0,14,(2000,14))*2
    ix = np.stack([blocks,blocks+1],axis=-1).reshape(2000,28)
    count = n.sum(axis=-1)[ix].sum(axis=1)
    raw = (err.sum(axis=-1)[ix].sum(axis=1)/count)@WEIGHT
    draws = {}
    for name,m in mappings.items():
        if m is None:
            continue
        squared_error = (n*m*m - 2*y*m+y).sum(axis=-1)
        draws[name] = raw-(squared_error[ix].sum(axis=1)/count)@WEIGHT
        summaries[name]["brier_improvement_ci"] = np.quantile(draws[name],[.025,.975],axis=0).T.tolist()
    if "two_zone" in draws and "shared" in draws:
        summaries["two_zone"]["vs_shared_improvement_ci"] = np.quantile(draws["two_zone"]-draws["shared"],[.025,.975],axis=0).T.tolist()
    return summaries


def dump(name,obj):
    (OUT/name).write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blind",action="store_true")
    args = parser.parse_args()
    if args.blind:
        spec = json.loads((OUT/"freeze.json").read_text())
        name = spec["finalist"]
        m = np.array(spec["curves"][name])
        days, coverage = collect("2026-02-16",ROOT/"cache/round2-blind",3)
        dump("blind.json",dict(coverage=coverage,results=compare(days,{"raw":None,name:m})))
        return
    dev, dev_cov = collect("2025-11-24",DATA,1)
    mappings = calibrate(dev)
    curves = {k:v.tolist() for k,v in mappings.items() if v is not None}
    dump("development-fit.json",dict(curves=curves,coverage=dev_cov))
    val, coverage = collect("2025-12-22",DATA,1)
    scores = compare(val,mappings)
    eligible = [k for k in curves if scores[k]["brier_improvement_ci"][2][0]>0 and all(scores[k]["weighted_brier"][i]<=scores["raw"]["weighted_brier"][i] for i in (3,4))]
    winner = min(eligible,key=lambda k:scores[k]["weighted_brier"][2]) if eligible else None
    dump("selection.json",dict(coverage=coverage,results=scores,finalist=winner))
    if winner:
        dump("freeze.json", dict(finalist=winner,curves={winner:curves[winner]},source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    print("Finalist",winner,flush=True)


if __name__ == "__main__":
    main()
