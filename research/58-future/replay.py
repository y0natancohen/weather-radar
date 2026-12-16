"""Evaluate radar projections against complete five-minute Coast targets."""
import argparse
import csv
from datetime import datetime, timedelta
import gzip
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import softmax

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "57-now"))
from fit import ZONE, features, fit, sample
from rain_target import TARGET, labels
from calibration import HORIZONS, horizon_models
from champion import predict
sys.path.insert(0, str(HERE.parent / "49-coast-combinations"))
from extra_reference import base_probs, gauge_features


def midnight(month):
    return int(datetime(2026, month, 1, tzinfo=ZONE).timestamp() // 60)


def splits(issue, lead):
    first = issue - 25
    last = issue + lead + 2
    return (last < midnight(1),
            (first >= midnight(1)) & (last < midnight(7)),
            first >= midnight(7))


def data():
    with gzip.open(HERE / "projections.csv.gz", "rt") as f:
        rows = np.loadtxt(f, delimiter=",", skiprows=1)
    with gzip.open(HERE.parent / "57-now/projections.csv.gz", "rt") as f:
        expected = np.loadtxt(f, delimiter=",", skiprows=1, usecols=0)
    if not np.array_equal(expected, rows[:, 0]) or not np.isfinite(rows).all():
        raise ValueError("Mismatched radar cohort or invalid projection")
    issue = expected.astype(int)
    fields = rows[:, 1:].reshape(len(rows), 4, 3)
    start = issue.min() - 1440
    mm = np.full(issue.max()-start+max(HORIZONS)+1441, np.nan)
    with gzip.open(HERE.parent / "32-maximum/gauge.csv.gz", "rt") as f:
        for row in csv.DictReader(f):
            i = int(datetime.fromisoformat(row["target"]).timestamp()//60) - start
            if 0 <= i < len(mm):
                mm[i] = float(row["mm"])
    weights = sample()[4]
    return issue, fields, weights, mm, start


def reference_inputs(issue, fields, mm, start):
    keys = {datetime.fromtimestamp(int(t-10)*60, ZONE).strftime("%Y%m%d%H%M"): i
            for i,t in enumerate(issue)}
    radar = np.full((len(issue), len(HORIZONS), 3), np.nan)
    with gzip.open(HERE.parent / "32-maximum/radar.csv.gz", "rt") as f:
        for row in csv.DictReader(f):
            h = int(row["horizon"])
            if h in HORIZONS and row["scan"] in keys:
                radar[keys[row["scan"]], HORIZONS.index(h)] = [
                    float(row[k]) for k in ("growth", "live", "max5")]
    if not np.isfinite(radar).all() or not np.allclose(radar[:,:,0], fields[:,1:,0], atol=1e-6):
        raise ValueError("Reference projections do not match the issue cohort")
    history = {i: mm[i] for i in np.flatnonzero(np.isfinite(mm))}
    gauge = np.array([gauge_features(history, int(t-start)) for t in issue])
    return {h: np.column_stack([radar[:,j], gauge]) for j,h in enumerate(HORIZONS)}


def storm_ids(mm, targets):
    tips = np.flatnonzero(mm > 0)
    gaps = np.cumsum(~np.isfinite(mm))
    separate = (np.diff(tips) > 360) | (np.diff(gaps[tips]) > 0)
    events = np.cumsum(np.r_[True, separate])
    idx = np.searchsorted(tips, targets-2)
    if (idx >= len(tips)).any() or (tips[idx] > targets+2).any():
        raise ValueError("Wet target without a matching tip")
    return events[idx]


def diagnostics(target, mm, start, y, w, inputs, forecasts, winner):
    wet = y > 0
    previous = labels(mm, target-5)
    active = (inputs[:, :3].max(axis=1)>0) | (inputs[:,4]>0) | (inputs[:,6]>0)
    days = [datetime.fromtimestamp(int(t+start)*60, ZONE).date() for t in target]
    dry_days = set()
    for day in set(days):
        lo = int(datetime.combine(day, datetime.min.time(), ZONE).timestamp()/60)-start
        hi = int(datetime.combine(day + timedelta(days=1), datetime.min.time(), ZONE).timestamp()/60)-start
        if lo >= 0 and hi <= len(mm) and np.all(mm[lo:hi] == 0):
            dry_days.add(day)
    groups = {"active": active, "active_dry": active & ~wet, "quiet_dry": ~active & ~wet,
              "onset": wet & (previous == 0), "continuation": wet & (previous > 0),
              "cessation": ~wet & (previous > 0), "dry_days": np.array([d in dry_days for d in days])}
    storms = storm_ids(mm, target[wet])
    scores = {}
    wet_losses = {}
    for name in dict.fromkeys(["served", "phase43", winner]):
        q = forecasts[name]
        loss = np.cumsum(q-np.eye(5)[y], axis=1)[:,:4]**2
        wet_losses[name] = loss[wet].mean(axis=1)
        scores[name] = dict(threshold_brier=np.average(loss, weights=w, axis=0).tolist(),
            slices={k: dict(n=int(mask.sum()), rps=np.average(loss[mask].mean(axis=1), weights=w[mask]),
                            forecast=np.average(1-q[mask,0], weights=w[mask]),
                            observed=np.average(wet[mask], weights=w[mask]))
                    for k,mask in groups.items() if mask.any()})
    differences = {}
    for name in ("served", "phase43"):
        delta = wet_losses[winner] - wet_losses[name]
        differences[name] = dict(
            wet_rps_delta=[np.average(delta[storms==k], weights=w[wet][storms==k]) for k in np.unique(storms)],
            wet_rps_ci=intervals(delta[:,None], w[wet], storms)[0].tolist())
    return dict(class_counts=np.bincount(y, minlength=5).tolist(), storms=len(np.unique(storms)),
                paired_by_storm=differences, models=scores)


def errors(forecast, truth):
    cumulative = np.cumsum(forecast-truth, axis=1)[:, :4]**2
    return np.column_stack([cumulative[:, 0], cumulative.mean(axis=1)])


def choose(scores):
    eligible = [name for name, score in scores.items() if np.all(score < scores["served"])]
    return min(eligible, key=lambda name: scores[name][1], default="served")


def intervals(delta, weights, days):
    _, groups = np.unique(days, return_inverse=True)
    totals = np.bincount(groups, weights)
    sums = np.column_stack([np.bincount(groups, col*weights) for col in delta.T])
    rng = np.random.default_rng(58)
    draws = rng.integers(len(totals), size=(5000, len(totals)))
    estimates = sums[draws].sum(axis=1) / totals[draws].sum(axis=1)[:, None]
    return np.quantile(estimates, [.025, .975], axis=0).T


def check_refit(x, refitted, frozen):
    # L-BFGS can stop at different coefficients across BLAS builds. Bound the
    # effect on every row and class before replaying the published fit.
    np.testing.assert_allclose(softmax(x @ refitted, axis=1), softmax(x @ frozen, axis=1),
                               atol=0.0005, rtol=0)


def evaluate(lead, issue, fields, weights, mm, start, references, frozen=None):
    target = issue + lead - start
    classes = labels(mm, target)
    train, select, confirm = [mask & (classes >= 0) for mask in splits(issue, lead)]
    truth = np.eye(5)[np.maximum(classes, 0)]
    projected = features(*fields[:, HORIZONS.index(lead)+1].T)
    current = features(*fields[:, 0].T)
    inputs = {"coverage": projected[:, :2], "echo": projected,
              "echo_local": np.column_stack([projected, current[:, 1:]])}
    model = horizon_models()[lead]
    forecasts = {"served": np.array([predict(model, float(g))["probabilities"]
                                     for g in fields[:, HORIZONS.index(lead)+1, 0]])}
    params = {}
    for name, x in inputs.items():
        b = fit(x[train], truth[train], weights[train])
        if frozen is not None:
            stored = np.asarray(frozen[name])
            check_refit(x, b, stored)
            b = stored
        forecasts[name] = softmax(x @ b, axis=1)
        params[name] = b.tolist()
    losses = {name: errors(q, truth) for name, q in forecasts.items()}
    selection = {k: np.average(v[select], axis=0, weights=weights[select]) for k,v in losses.items()}
    winner = choose(selection)
    # Preserve the prespecified choice before adding the retrospective reference audit.
    forecasts["phase43"] = base_probs(references[lead], lead)
    losses["phase43"] = errors(forecasts["phase43"], truth)
    selection["phase43"] = np.average(losses["phase43"][select], axis=0, weights=weights[select])
    w = weights[confirm]
    wet = classes[confirm] > 0
    days = [datetime.fromtimestamp(int(t)*60, ZONE).date() for t in issue[confirm]]
    scores = {}
    for name, q in forecasts.items():
        chance = 1-q[confirm, 0]
        scores[name] = dict(selection=selection[name].tolist(),
            confirmation=np.average(losses[name][confirm], axis=0, weights=w).tolist(),
            detection=np.average(chance[wet]>.5, weights=w[wet]),
            false_alarm=np.average(chance[~wet]>.5, weights=w[~wet]))
    ci = intervals((losses[winner]-losses["served"])[confirm], w, days)
    audit = diagnostics(target[confirm], mm, start, classes[confirm], w, references[lead][confirm],
                        {k:q[confirm] for k,q in forecasts.items()}, winner)
    return dict(diagnostics=audit, counts=[int(m.sum()) for m in (train, select, confirm)], days=len(set(days)),
                wet=int(wet.sum()), choice=winner, scores=scores, delta_ci=ci.tolist(),
                beats_served_intervals=bool((ci[:, 1]<0).all()), coefficients=params)


def check_result(actual, expected):
    if isinstance(expected, dict):
        if actual.keys() != expected.keys():
            raise ValueError("Replay fields changed")
        for key in expected:
            check_result(actual[key], expected[key])
    elif isinstance(expected, (list, float)):
        np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=1e-4)
    elif actual != expected:
        raise ValueError(f"Replay changed from {expected} to {actual}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    dataset = data()
    issue, fields, _, mm, start = dataset
    references = reference_inputs(issue, fields, mm, start)
    path = HERE / "results.json"
    expected = json.loads(path.read_bytes()) if args.check else None
    result = {"target_id": TARGET, "leads": {}}
    for lead in HORIZONS:
        frozen = expected["leads"][str(lead)]["coefficients"] if args.check else None
        result["leads"][str(lead)] = evaluate(lead, *dataset, references, frozen)
    result["equal_lead_confirmation"] = {
        name: np.mean([row["scores"][row["choice"] if name == "selected" else name]["confirmation"]
                       for row in result["leads"].values()], axis=0).tolist()
        for name in ("served", "phase43", "selected")}
    if args.check:
        check_result(result, expected)
    else:
        path.write_text(json.dumps(result, allow_nan=False, indent=2)+"\n")
