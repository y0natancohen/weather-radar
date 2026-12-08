"""Verify a measured-surface-wind gauge proxy against withheld station outcomes."""
from datetime import datetime, timedelta, timezone
from itertools import combinations
import json
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "43-peak"), str(HERE.parent / "07-point")]
from ground_truth import labels
from weather import ground_rows

ZONE = ZoneInfo("Asia/Jerusalem")
STANDARD = timezone(timedelta(hours=2))
PERIODS = {"february": ("2026-02-01", "2026-03-01"),
           "confirmation": ("2026-11-23", "2026-12-07")}
METHODS = {"nearest": 3, "same_donor": 4, "transport": 5}
WIND_SENSOR = "178"
MIN_SPEED = 1.0  # m/s
MAX_LAG = 90  # minutes
MAX_CROSS_TRACK = 3.0  # km
COS_ALIGNMENT = np.cos(np.deg2rad(30.0))


def clock(day):
    return int(datetime.fromisoformat(day).replace(tzinfo=ZONE).timestamp() // 60)


def offset(source, target):
    """Local east/north displacement from source to target, in kilometers."""
    lat1, lon1 = source
    lat2, lon2 = target
    return np.array([(lon2-lon1)*np.cos(np.deg2rad((lat1+lat2)/2)), lat2-lat1])*111.195


def winds(times):
    records = ground_rows()
    speed = np.full(len(times), np.nan)
    toward = np.full((len(times), 2), np.nan)
    for i,t in enumerate(times):
        stamp = datetime.fromtimestamp(int(t//10*10)*60, STANDARD).strftime("%Y%m%d%H%M")
        row = records.get(f"{WIND_SENSOR}/{stamp}", {})
        ws, wd = row.get("WS"), row.get("WD")
        if ws in (None, "-", "") or wd in (None, "-", ""):
            continue
        ws, wd = float(ws), float(wd)
        if not np.isfinite(ws+wd) or ws<0 or not 0<=wd<=360:
            raise ValueError("Invalid observed surface wind")
        angle = np.deg2rad(wd)
        speed[i] = ws
        toward[i] = -np.array([np.sin(angle), np.cos(angle)])
    return speed, toward


def lag_for(displacement, speed, toward):
    km = np.linalg.norm(displacement)
    along = displacement @ toward
    cross = abs(displacement[0]*toward[1] - displacement[1]*toward[0])
    if speed < MIN_SPEED or along < COS_ALIGNMENT*km or cross > MAX_CROSS_TRACK:
        return None
    lag = round(along / (speed*.06))
    if not 1 <= lag <= MAX_LAG:
        return None
    return lag


def storm_ids(mm, lo, hi):
    """Cluster network rain with a six-hour gap, retaining one-hour event shoulders."""
    region_wet = np.any((mm[:,lo:hi]>0), axis=0)
    indices = np.flatnonzero(region_wet)
    ids = np.zeros(hi-lo, dtype=int)
    if len(indices):
        for i,g in enumerate(np.split(indices, np.flatnonzero(np.diff(indices)>360)+1), start=1):
            ids[max(0,g[0]-60):min(len(ids),g[-1]+61)] = i
    return ids


def assemble(gauges, start, end):
    lo, hi = clock(start), clock(end)
    # Shifted donor windows can begin before the first verifying timestamp.
    origin = lo-MAX_LAG-5
    sites = list(gauges)
    mm = np.full((len(sites), hi+6-origin), np.nan)
    for i,k in enumerate(sites):
        for t,v in gauges[k][2].items():
            if origin <= t < origin+mm.shape[1]:
                mm[i,t-origin] = v
    label = np.stack([labels(row, np.arange(mm.shape[1])) for row in mm])
    times = np.arange(lo+5,hi-5,5)
    speed,toward = winds(times)
    storms = storm_ids(mm,lo-origin,hi-origin)
    rows, counts = [], {}
    nearest_population = {}
    for j,k in enumerate(sites):
        candidates = sorted((i for i in range(len(sites)) if i != j),
                            key=lambda i: np.linalg.norm(offset(gauges[sites[i]][:2], gauges[k][:2])))
        vectors = [(i,offset(gauges[sites[i]][:2],gauges[k][:2])) for i in candidates]
        nearest = candidates[0]
        both_nearest = []
        eligible = wind_ok = support = matched = wet_eligible = wet_matched = 0
        for n,t in enumerate(times):
            idx = t-origin
            truth = label[j,idx]
            if truth < 0:
                continue
            eligible += 1
            wet_eligible += truth > 0
            if label[nearest,idx]>=0:
                both_nearest.append([j,t,truth,label[nearest,idx]])
            if not np.isfinite(speed[n]):
                continue
            wind_ok += 1
            for donor,displacement in vectors:
                lag = lag_for(displacement, speed[n], toward[n])
                if lag is not None:
                    break
            else:
                continue
            support += 1
            controls = [label[nearest,idx], label[donor,idx], label[donor,idx-lag]]
            if min(controls) < 0:
                continue
            matched += 1
            wet_matched += truth > 0
            rows.append([j,t,truth,*controls,storms[t-lo],donor,lag])
        nearest_population[k] = metrics(np.array(both_nearest,dtype=int).reshape(-1,4),3)
        counts[k] = [int(v) for v in (eligible,wind_ok,support,matched,wet_eligible,wet_matched)]
    return sites, np.asarray(rows,dtype=int).reshape(-1,9), counts, nearest_population


def ratio(a,b):
    return round(float(a/b),5) if b else None


def metrics(rows, col):
    y, pred = rows[:,2], rows[:,col]
    tp = np.sum((y>0)&(pred>0))
    fp = np.sum((y==0)&(pred>0))
    fn = np.sum((y>0)&(pred==0))
    return dict(n=len(y), wet=int(np.sum(y>0)), tp=int(tp), fp=int(fp), fn=int(fn),
                precision=ratio(tp,tp+fp), recall=ratio(tp,tp+fn), csi=ratio(tp,tp+fp+fn),
                exact=ratio((y==pred).sum(),len(y)), rps=ratio(abs(y-pred).sum(),4*len(y)))


def paired_storms(rows, control):
    # For deterministic ordinal labels, normalized RPS is class distance divided by four.
    y = rows[:,2]
    delta = (abs(rows[:,5]-y) - abs(rows[:,control]-y))/4
    groups = sorted(set(rows[:,6])- {0})
    sums = np.array([delta[rows[:,6]==k].sum() for k in groups])
    counts = np.array([(rows[:,6]==k).sum() for k in groups])
    if len(groups)<2:
        return dict(storms=len(groups))
    bootstrap = np.random.default_rng(44).integers(0,len(groups),size=(5000,len(groups)))
    draws = sums[bootstrap].sum(axis=1)/counts[bootstrap].sum(axis=1)
    return dict(storms=len(groups), matched=int(counts.sum()), better=int((sums<0).sum()),
                worse=int((sums>0).sum()), delta=ratio(sums.sum(),counts.sum()),
                ci=np.quantile(draws,[.025,.975]).round(5).tolist(),
                deltas=(sums/counts).round(5).tolist())


def grid_coverage(gauges, start, end):
    lo, hi = clock(start), clock(end)
    times = np.arange(lo+5,hi-5,5)
    speed,toward = winds(times)
    origin = lo-MAX_LAG-5
    names = list(gauges)
    peak_by_site = {}
    for name, (_, _, readings) in gauges.items():
        mm = np.full(hi+6-origin,np.nan)
        for t, amount in readings.items():
            if origin <= t < origin + len(mm):
                mm[t-origin] = amount
        peak_by_site[name] = labels(mm,np.arange(len(mm)))
    coverage = {}
    for north in (-2,0,2):
        for east in (-2,0,2):
            cell = (32.08+north/111.195, 34.78+east/(111.195*np.cos(np.deg2rad(32.08))))
            vectors = sorted(((name,offset(gauges[name][:2],cell)) for name in names),
                             key=lambda item: np.linalg.norm(item[1]))
            donors = {name:0 for name in names}
            wet = 0
            for i,t in enumerate(times):
                if not np.isfinite(speed[i]):
                    continue
                for name,vector in vectors:
                    lag = lag_for(vector,speed[i],toward[i])
                    if lag is None:
                        continue
                    result = peak_by_site[name][t-origin-lag]
                    if result>=0:
                        donors[name] += 1
                        wet += result>0
                    break
            supported = sum(donors.values())
            coverage[f"east_{east}_north_{north}_km"] = dict(eligible=len(times), supported=supported,
                wet=int(wet), fraction=ratio(supported,len(times)), donors=donors,
                nearest_km=round(float(np.linalg.norm(vectors[0][1])),2))
    return coverage


def report(gauges):
    out = {"distances_km":{f"{a}/{b}":round(float(np.linalg.norm(offset(gauges[a][:2],gauges[b][:2]))),2)
                           for a,b in combinations(gauges,2)}}
    for period, (start,end) in PERIODS.items():
        sites,rows,coverage,nearest_population = assemble(gauges,start,end)
        out[period] = dict(coverage=coverage, nearest_all_available=nearest_population, scores={})
        for j, k in enumerate([*sites, "network", "dense_targets"]):
            if k == "network":
                panel = rows
            elif k == "dense_targets":
                indices = [i for i,key in enumerate(sites) if key in ("coast","nahshon","ariel")]
                panel = rows[np.isin(rows[:,0],indices)]
            else:
                panel = rows[rows[:,0]==j]
            out[period]["scores"][k] = {method:metrics(panel,col) for method,col in METHODS.items()}
            out[period]["scores"][k]["paired_storm_delta"] = {
                name:paired_storms(panel,col) for name,col in METHODS.items() if name!="transport"}
            out[period]["scores"][k]["median_lag_minutes"] = float(np.median(panel[:,8])) if len(panel) else None
    out["grid_confirmation"] = grid_coverage(gauges,*PERIODS["confirmation"])
    return out


if __name__ == "__main__":
    from sites import load_gauges
    print(json.dumps({"direct":report(load_gauges()), "reconciled":report(load_gauges(reconciled=True))},
                     indent=2, allow_nan=False))
