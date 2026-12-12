"""Train and verify timestamp-specific ordinal forecasts from all available radar/gauge pairs."""
import csv
import gzip
import json
from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "31-classes"))
from data import HORIZONS, load
from evaluate_classes import ranked_errors, interval
from model import CUTS, baseline, fit, predict, radar_bin

LOCAL = ZoneInfo("Asia/Jerusalem")
NAMES = ["Dry", "Very light rain", "Light rain", "Moderate rain", "Heavy rain"]


def minute(stamp):
    return int(stamp.timestamp() // 60)


def midnight(day):
    return minute(datetime.fromisoformat(day).replace(tzinfo=LOCAL))


TEST = {"february": (midnight("2026-02-01"), midnight("2026-03-01")),
        "november": (midnight("2026-11-23"), midnight("2026-12-07"))}


def training_mask(first, last, cutoff):
    keep = last < cutoff
    for lo, hi in TEST.values():
        keep &= (last < lo) | (first >= hi)
    return keep


def previous_calendars(first, last):
    periods = [("2024-11-10","2025-01-05"), ("2025-11-24","2025-12-22")]
    return np.logical_or.reduce([(first >= midnight(a)) & (last < midnight(b)) for a,b in periods])


def labels(ticks):
    valid = ticks >= 0
    complete = np.convolve(valid.astype(int), np.ones(5, dtype=int), mode="same") == 5
    total = np.convolve(np.maximum(ticks, 0), np.ones(5, dtype=int), mode="same")
    wet_class = np.select([total == 1, total == 2, total <= 6], [1, 2, 3], default=4)
    return np.where(complete, np.where(ticks == 0, 0, wet_class), -1)


def gauge():
    with gzip.open(HERE / "gauge.csv.gz", "rt") as f:
        readings = [(minute(datetime.fromisoformat(r["target"])), float(r["mm"])) for r in csv.DictReader(f)]
    stamps, values = map(np.asarray, zip(*readings))
    start = int(stamps.min())
    ticks = np.full(int(stamps.max()) - start + 1, -1, dtype=np.int16)
    rounded = np.rint(values*10)
    if np.any(values < 0) or not np.allclose(rounded, values*10) or len(stamps) != len(np.unique(stamps)):
        raise ValueError("Invalid or duplicate gauge increments")
    ticks[stamps - start] = rounded.astype(np.int16)
    return start, labels(ticks)


@lru_cache(maxsize=256)
def scan_minute(scan):
    return minute(datetime.strptime(scan, "%Y%m%d%H%M").replace(tzinfo=LOCAL))


def read_radar(*, include_growth=False):
    groups = {h: [] for h in HORIZONS}
    with gzip.open(HERE / "radar.csv.gz", "rt") as f:
        for r in csv.DictReader(f):
            groups[int(r["horizon"])].append((scan_minute(r["scan"]), radar_bin(r), float(r["growth"])))
    result = {}
    for h, rows in groups.items():
        scans, bins, raw = np.array(sorted(rows)).T
        result[h] = (scans.astype(int), bins.astype(int))
        if include_growth:
            result[h] += (raw,)
    return result


def match(scans, bins, h, start, truth):
    # Between scan clocks, the last projection stays available. Only its age changes.
    phase = np.arange(5)
    target = (scans[:,None] + 10 + h + phase).ravel()
    if len(set(target)) != len(target):
        raise ValueError("Overlapping target clocks in one horizon")
    idx = target - start
    valid = (idx >= 0) & (idx < len(truth))
    y = truth[np.clip(idx, 0, len(truth)-1)]
    valid &= y >= 0
    return tuple(x[valid] for x in (np.repeat(scans,5), target, np.repeat(bins,5), y))


def counts(y):
    return np.bincount(y, minlength=5)


def table(bins, y, prior):
    joint = np.bincount(bins * 5 + y, minlength=(len(CUTS)+1)*5).reshape(-1,5)
    # The local frame cache overrepresents some storms. Anchor class frequency to historical gauge time.
    total = joint.sum(axis=0)
    if np.any(total == 0):
        raise ValueError("Missing training class")
    weighted = joint * (prior * total.sum() / total)
    return (weighted + 20*prior) / (weighted.sum(axis=1)[:,None]+20)


def growth_probability(raw, coeff):
    z = np.clip((raw-coeff["mean"][0])/coeff["scale"][0],-10,10)
    return 1/(1+np.exp(-(coeff["beta"][0]+coeff["beta"][1]*z)))


def wet_mix(distribution, wet):
    q = np.asarray(distribution)[1:]
    return np.r_[1-wet, wet*q/q.sum()]


def forecast(model, horizon, features, *, keep_growth=False):
    if model["classes"] != NAMES or model["cuts"] != list(CUTS):
        raise ValueError("Incompatible rain class definitions or radar bins")
    probs = model["probabilities"][str(horizon)][radar_bin(features)]
    if keep_growth:
        wet = growth_probability(float(features["growth"]),model["growth_coefficients"][str(horizon)])
        probs = wet_mix(probs,wet)
    return dict(zip(NAMES, probs, strict=True))


def old_training():
    rows = []
    for name in ("train_old", "train"):
        batch, _ = load(name)
        rows.extend(relabel(r) for r in batch)
    return fit(rows)


def relabel(r):
    return dict(r, label=1 if r["allowed"] == [1,2] else r["label"])


def verify(rows):
    w = np.array([r['weight'] for r in rows])
    y = np.array([r['label'] for r in rows])
    scores = {}
    for key in ('expanded','original','constant','growth_mix','same_method_short','expanded_wet_mix'):
        p = np.array([r[key] for r in rows])
        scores[key] = ranked_errors(p,y).mean(axis=1)
    point = {k:float(np.average(v,weights=w)) for k,v in scores.items()}
    point.update(n=len(y), counts=counts(y).tolist())
    outcomes = np.eye(5)[y]
    point["brier_per_class"] = {k:np.average((np.array([r[k] for r in rows])-outcomes)**2,
                                             weights=w,axis=0).tolist() for k in scores}
    for k in ('original','constant','growth_mix','same_method_short'):
        point['gain_vs_'+k] = 1-point['expanded']/point[k]
        point['ci_vs_'+k] = interval(rows,w,scores['expanded'],scores[k])
    point["wet_mix_gain_vs_growth_mix"] = 1-point["expanded_wet_mix"]/point["growth_mix"]
    point["wet_mix_ci_vs_growth_mix"] = interval(rows,w,scores["expanded_wet_mix"],scores["growth_mix"])
    return point


def main():
    start, truth = gauge()
    stamps = np.arange(start, start+len(truth))
    end = start + len(truth) + 3
    binary = json.loads((HERE.parent/"07-point/lock.json").read_text())["finalist"]
    if binary["spec"]["name"] != "growth" or binary["spec"]["columns"] != ["growth"]:
        raise ValueError("Expected frozen one-feature calibrated growth model")
    coeff = {h:binary["maps"][f"10/{h}"] for h in HORIZONS}
    roster = {**{p:lo for p,(lo,_) in TEST.items()}, "final":end}
    priors = {}
    for p, cutoff in roster.items():
        selected = (truth >= 0) & training_mask(stamps-2, stamps+2, cutoff)
        freq = counts(truth[selected]) + .5
        priors[p] = freq/freq.sum()
    short_freq = counts(truth[(truth>=0) & previous_calendars(stamps-2,stamps+2)]) + .5
    radar = read_radar(include_growth=True)
    compact = old_training()
    with gzip.open(HERE.parent / "07-point/predictions.csv.gz", "rt") as f:
        growth = {(r["split"], r["scan"], int(r["horizon"])): float(r["p"]) for r in csv.DictReader(f)
                  if r["model"] == "finalist" and r["age"] == "10"}
    samples = {p:[relabel(r) for r in load(p)[0]] for p in TEST}
    scores, facts, tables, dense = {}, {}, {}, {}
    first_day = datetime.fromtimestamp(start*60,LOCAL).date() - timedelta(days=1)
    last_day = datetime.fromtimestamp(end*60,LOCAL).date() + timedelta(days=2)
    midnights = [midnight((first_day+timedelta(days=i)).isoformat()) for i in range((last_day-first_day).days)]
    for h in HORIZONS:
        origins, bins, raw = radar[h]
        sc,t,b,y = match(origins,bins,h,start,truth)
        origin_bin = dict(zip(origins,bins,strict=True))
        short = previous_calendars(sc-15,t+2)
        short_table = table(b[short], y[short], short_freq/short_freq.sum())
        facts[h] = {}
        dense[h] = {}
        records = []
        for p,cutoff in roster.items():
            sel = training_mask(sc-15,t+2,cutoff)
            yt = y[sel]; target_days = np.searchsorted(midnights,t[sel],side="right")
            tab = table(b[sel],yt,priors[p])
            facts[h][p] = dict(targets=int(sel.sum()), dates=len(np.unique(target_days)), counts=counts(yt).tolist(),
                                days_per_class=[len(np.unique(target_days[yt==i])) for i in range(5)],
                                grid_counts=counts(y[sel & (t%5==0)]).tolist(),
                                first=datetime.fromtimestamp(int(t[sel].min())*60,LOCAL).isoformat(),
                                last=datetime.fromtimestamp(int(t[sel].max())*60,LOCAL).isoformat())
            if p == "final":
                # Compare with the same issue clocks, input lookback and exact label-window eligibility.
                grid_scan = ((stamps-h-10)//5)*5
                possible = (truth>=0) & (grid_scan>=midnight("2023-12-01")) & training_mask(grid_scan-15,stamps+2,cutoff)
                facts[h][p]["gauge_eligible_radar_era"] = counts(truth[possible]).tolist()
                facts[h][p]["matched_radar_era"] = counts(y[sel & (sc>=midnight("2023-12-01"))]).tolist()
                tables[h] = tab.tolist()
                continue
            lo, hi = TEST[p]
            inside = (sc-15 >= lo) & (t+2 < hi)
            observed = y[inside]
            new_probs = tab[b[inside]]
            previous = np.array(compact["probabilities"][str(h)])[b[inside]]
            new_errors = ranked_errors(new_probs,observed).mean(axis=1)
            old_errors = ranked_errors(previous,observed).mean(axis=1)
            wet = growth_probability(raw[np.searchsorted(origins,sc[inside])], coeff[h])
            split = new_probs[:,1:]/new_probs[:,1:].sum(axis=1,keepdims=True)
            mixed = np.column_stack((1-wet,wet[:,None]*split))
            small_prior = np.array(compact["baseline"][str(h)])[1:]
            old_mixed = np.column_stack((1-wet,wet[:,None]*small_prior/small_prior.sum()))
            mix_error = ranked_errors(mixed,observed).mean()
            ref_error = ranked_errors(old_mixed,observed).mean()
            d = np.searchsorted(midnights,t[inside],side="right")
            dense[h][p] = dict(targets=len(observed), class_counts=counts(observed).tolist(),
                               rainy_dates=len(np.unique(d[observed>0])),
                               days_per_class=[len(np.unique(d[observed==i])) for i in range(5)],
                               expanded=float(new_errors.mean()), original=float(old_errors.mean()),
                               vs_original=1-float(new_errors.mean()/old_errors.mean()),
                               class_observed=(counts(observed)/len(observed)).tolist(),
                               class_forecast=new_probs.mean(axis=0).tolist(),
                               growth_intensity_mix=float(mix_error), growth_constant_mix=float(ref_error),
                               vs_fixed_mix=1-float(mix_error/ref_error))
            for r in samples[p]:
                if r['horizon'] != h:
                    continue
                k = radar_bin(r)
                if origin_bin[scan_minute(r["scan"])] != k:
                    raise ValueError("Archived and fixed-panel radar projections disagree")
                wet = growth[p,r["scan"],h]
                if abs(wet-growth_probability(r["growth"],coeff[h])) > 1e-7:
                    raise ValueError("Stored growth probability differs from reconstruction")
                constant = np.array(baseline(compact,r))
                mixture = [1-wet, *(wet*constant[1:]/constant[1:].sum())]
                records.append(dict(r,panel=p,expanded=tab[k],original=predict(compact,r),
                                    constant=constant,growth_mix=mixture,same_method_short=short_table[k],
                                    expanded_wet_mix=wet_mix(tab[k],wet)))
        scores[h] = {p:verify([r for r in records if r["panel"] == p]) for p in TEST}
        scores[h]["pooled"] = verify(records)
    for file, payload in [('scores',scores),('dense',dense),('coverage',facts),('model',dict(classes=NAMES,cuts=CUTS,
             probabilities=tables, growth_coefficients=coeff, gauge_prior=priors['final'].tolist(),age_minutes=[10,11,12,13,14]))]:
        (HERE/(file+'.json')).write_text(json.dumps(payload,indent=2,allow_nan=False)+'\n')


if __name__ == "__main__":
    main()
