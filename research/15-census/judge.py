"""Verify frozen five-minute forecasts for every supported winter target."""
from collections import defaultdict
import csv
from datetime import datetime, timedelta
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
PREVIOUS = RESEARCH / "13-winter"
sys.path.insert(0, str(RESEARCH / "11-gauge"))
import trial as gauge
from judge_point import ZONE, gain_intervals
from observations import load_minutes
from tournament import predict

MODELS = ("growth", "live", "challenger")
START = datetime(2025, 1, 5, tzinfo=ZONE)
END = START + timedelta(weeks=8)
MINUTE = timedelta(minutes=1)
FLAGS = {"0": False, "1": True}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_rows(path, obs, previous):
    rows = []
    start = START + 70 * MINUTE
    with gzip.open(path, "rt") as stream:
        for i, raw in enumerate(csv.DictReader(stream)):
            scan = start + 5*i*MINUTE
            key = scan.strftime("%Y%m%d%H%M")
            target = scan + 15*MINUTE
            if raw["scan"] != key or datetime.fromisoformat(raw["target"]) != target or target >= END:
                raise ValueError(f"Unexpected scan or target for {key}")
            tip = obs.get(target)
            y = None if raw["y"] == "" else int(raw["y"])
            if y != (None if tip is None else int(tip > 0)):
                raise ValueError(f"Incorrect label for {key}")
            tail = [obs.get(scan - (10+j)*MINUTE) for j in range(60)]
            history = None not in tail
            stratum = ("missing_target" if y is None else "wet" if y else
                       "dry_missing_history" if not history else "dry_recent_rain" if any(tail) else "dry_no_recent_rain")
            if FLAGS[raw["history"]] != history or (y is not None and raw["stratum"] != stratum):
                raise ValueError(f"Mismatch in gauge history for {key}")
            old = previous.get(key)
            weighted = bool(old and old["weighted"])
            weight = None if raw["weight"] == "" else float(raw["weight"])
            calendar = scan.hour%3 == 0 and scan.minute == 0
            if FLAGS[raw["weighted"]] != weighted or weight != (old["weight"] if weighted else None) or FLAGS[raw["calendar"]] != calendar:
                raise ValueError(f"Incorrect earlier panel membership for {key}")
            supported = FLAGS[raw["supported"]]
            probabilities = {}
            for k in MODELS:
                value = raw["p_"+k]
                if supported:
                    p = float(value)
                    if not 0 < p < 1:
                        raise ValueError(f"Invalid {k} probability for {key}")
                    probabilities[k] = p
                elif value != "":
                    raise ValueError(f"Unexpected {k} probability without radar at {key}")
            rows.append(dict(scan=key, target=target, day=target.date().isoformat(), y=y,
                             horizon=5, history=history, stratum=stratum, weighted=weighted,
                             weight=weight, calendar=calendar, supported=supported, **probabilities))
    if len(rows) != 16111:
        raise ValueError(f"Incomplete winter clock ({len(rows)})")
    return rows


def coverage(rows):
    return dict(scheduled=len(rows), observed=sum(r["y"] is not None for r in rows),
                radar=sum(r["supported"] for r in rows),
                paired=sum(r["supported"] and r["y"] is not None for r in rows),
                complete_gauge_history=sum(r["history"] for r in rows),
                wet_observed=sum(r["y"] == 1 for r in rows),
                wet_paired=sum(r["supported"] and r["y"] == 1 for r in rows))


def group_coverage(rows, key):
    groups = defaultdict(list)
    for row in rows:
        groups[row[key]].append(row)
    return {name: coverage(group) for name, group in sorted(groups.items())}


def score(rows, obs, weighted=False):
    weights = np.array([r["weight"] if weighted else 1. for r in rows])
    prepared = [dict(r, w=w) for r, w in zip(rows, weights)]
    preds = {k: np.asarray([r[k] for r in rows]) for k in MODELS}
    y = np.array([r["y"] for r in rows])
    summary = gauge.evaluate(prepared, preds, np.asarray([r["history"] for r in rows]), obs)
    errors = np.column_stack([(preds[k] - y)**2 for k in MODELS])
    losses = np.column_stack([np.ones(len(y)), errors])
    blocks = np.zeros((28,4))
    days = np.array([(r["target"].date() - START.date()).days for r in rows])
    np.add.at(blocks, days//2, weights[:,None]*losses)
    gains = gain_intervals([blocks])
    summary.update(gain_vs_growth=gains["reference"], gain_vs_live=gains["climatology"])
    edges = np.array([0., .01, .025, .05, .1, .2, .4, .6, .8, 1.])
    for k, p in preds.items():
        bins = []
        for lo, hi in zip(edges, edges[1:]):
            ix = (p>=lo) & (p<hi)
            if ix.any():
                bins.append(dict(lo=lo, hi=hi, n=int(ix.sum()), mass=float(weights[ix].sum()),
                                 forecast=float(np.average(p[ix],weights=weights[ix])),
                                 observed=float(np.average(y[ix],weights=weights[ix]))))
        summary["scores"][k]["calibration"] = bins
    daily = {}
    for day in np.unique(days):
        ix = days == day
        values = np.average(errors[ix], axis=0, weights=weights[ix])
        daily[(START + int(day)*timedelta(days=1)).date().isoformat()] = dict(
            n=int(ix.sum()), wet=int(y[ix].sum()), brier=dict(zip(MODELS,values.tolist())),
            absolute_gain_vs_growth=float(values[0]-values[2]))
    summary["daily"] = daily
    gain = errors[:,0] - errors[:,2]
    gain_by_stratum = {}
    strata = np.asarray([r["stratum"] for r in rows])
    for stratum in sorted(set(strata)):
        mask = strata == stratum
        gain_by_stratum[stratum] = dict(n=int(mask.sum()), mean_gain=float(
            np.average(gain[mask], weights=weights[mask])), total_contribution=float(weights[mask] @ gain[mask]/weights.sum()))
    summary["gain_by_stratum"] = gain_by_stratum
    # Only inspect neighbouring gauge measurements after forecasting the exact target minute.
    tails = {}
    for reference in ("growth", "challenger"):
        p = preds[reference]
        for label, outcome in (("dry_high", 0), ("wet_low", 1)):
            ix = np.flatnonzero(y == outcome)
            ranked = ix[np.argsort(-p[ix] if outcome == 0 else p[ix], kind="stable")]
            if not len(ranked):
                continue
            cutoff = p[ranked[min(19,len(ranked)-1)]]
            included = ix[p[ix] >= cutoff if outcome == 0 else p[ix] <= cutoff]
            traces = [[obs.get(rows[i]["target"] + delta*MINUTE) for delta in range(-5,6) if delta]
                      for i in included]
            complete = [trace for trace in traces if None not in trace]
            tails[reference+"_"+label] = dict(n=len(traces), complete=len(complete),
                                                other_wet=sum(any(trace) for trace in complete),
                                                probability_cutoff=float(cutoff))
    summary["largest_probability_errors_context"] = tails
    reference_total = weights @ errors[:,0]
    gain_total = weights @ gain
    omitted = {}
    for day in np.unique(days):
        mask = days == day
        remaining = reference_total - weights[mask] @ errors[mask,0]
        if remaining > 0 and (~mask).any():
            key = (START + int(day)*timedelta(days=1)).date().isoformat()
            omitted[key] = (gain_total - weights[mask] @ gain[mask])/remaining
    if omitted:
        summary["omit_one_date"] = dict(
            sign_flips=sum(bool(v*gain_total<0) for v in omitted.values()),
            minimum=float(min(omitted.values())), maximum=float(max(omitted.values())),
            minimum_omitted=min(omitted,key=omitted.__getitem__), maximum_omitted=max(omitted,key=omitted.__getitem__))
    index = {r["scan"]:r for r in rows}
    for entry in summary["cases"].values():
        row = index[entry["scan"]]
        entry.update(stratum=row["stratum"], history=row["history"], live=row["live"])
    return summary


def main():
    path = HERE / "predictions.csv.gz"
    previous = json.loads((PREVIOUS/"manifest.json").read_text())
    old_by_scan = {r["scan"]:r for r in previous["rows"]}
    gauge_dir = PREVIOUS/"cache/gauge"
    if {p.name:digest(p) for p in gauge_dir.glob("minute-*.json.gz")} != previous["gauge_sha256"]:
        raise ValueError("Winter gauge files changed")
    obs = load_minutes(cache=gauge_dir)
    rows = read_rows(path, obs, old_by_scan)
    manifest = json.loads((HERE/"manifest.json").read_text())
    for row, expected in zip(rows, manifest["rows"], strict=True):
        for key in ("scan", "supported", "y", "stratum", "weighted", "weight", "calendar"):
            if row[key] != expected[key]:
                raise ValueError(f"Forecast/manifest mismatch at {row['scan']} for {key}")
    known = [r for r in rows if r["y"] is not None]
    paired = [r for r in known if r["supported"]]
    census = score(paired, obs)
    samples = {}
    prior_scores = json.loads((PREVIOUS/"scores.json").read_text())["panels"]
    for key in ("weighted", "calendar"):
        selected = [r for r in known if r[key]]
        shared = [r for r in selected if r["supported"] and old_by_scan[r["scan"]]["supported"]]
        changed = [r["scan"] for r in selected if r["supported"] != old_by_scan[r["scan"]]["supported"]]
        sample = score(shared, obs, weighted=key=="weighted")
        old = prior_scores[key]
        if len(shared) == old["paired"]:
            for model in MODELS:
                if not np.isclose(sample["scores"][model]["brier"],old["metrics"]["scores"][model]["brier"],rtol=0.,atol=2e-8):
                    raise ValueError(f"Original {key} score does not reproduce for {model}")
        samples[key] = dict(supported_in_both=len(shared), support_changed=changed, n_original=old["paired"],
                            original_growth_skill=old["metrics"]["gain_vs_growth"]["brier_skill"], intersection=sample)
    lock = json.loads((RESEARCH/"07-point/lock.json").read_text())["climatology"]
    climate = float(predict([dict(age=10,horizon=5,features={})],lock)[0])
    fallback = [r if r["supported"] else dict(r, **{k:climate for k in MODELS}) for r in known]
    result = dict(predictions_sha256=digest(path), manifest_sha256=digest(HERE/"manifest.json"),
                  earlier_manifest_sha256=digest(PREVIOUS/"manifest.json"),
                  model_sha256=digest(RESEARCH/"12-departure/lock.json"),
                  radar_calibration_sha256=digest(RESEARCH/"07-point/lock.json"), coverage=coverage(rows), by_stratum=group_coverage(rows,"stratum"),
                  by_date=group_coverage(rows,"day"), census=census, fallback_probability=climate,
                  fallback=score(fallback,obs), previous_samples=samples)
    (HERE/"results.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
