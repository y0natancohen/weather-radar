"""Evaluate radar projections against complete five-minute Coast targets."""
import csv
from datetime import datetime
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
    start = issue.min()
    mm = np.full(issue.max()-start+max(HORIZONS)+3, np.nan)
    with gzip.open(HERE.parent / "32-maximum/gauge.csv.gz", "rt") as f:
        for row in csv.DictReader(f):
            i = int(datetime.fromisoformat(row["target"]).timestamp()//60) - start
            if 0 <= i < len(mm):
                mm[i] = float(row["mm"])
    weights = sample()[4]
    return issue, fields, weights, mm, start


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


def evaluate(lead, issue, fields, weights, mm, start):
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
        forecasts[name] = softmax(x @ b, axis=1)
        params[name] = b.tolist()
    losses = {name: errors(q, truth) for name, q in forecasts.items()}
    selection = {k: np.average(v[select], axis=0, weights=weights[select]) for k,v in losses.items()}
    winner = choose(selection)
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
    return dict(counts=[int(m.sum()) for m in (train, select, confirm)], days=len(set(days)),
                wet=int(wet.sum()), choice=winner, scores=scores, delta_ci=ci.tolist(),
                eligible_for_prospective_test=bool((ci[:, 1]<0).all()), coefficients=params)


if __name__ == "__main__":
    dataset = data()
    result = {"target_id": TARGET, "leads": {lead: evaluate(lead, *dataset) for lead in HORIZONS}}
    (HERE / "results.json").write_text(json.dumps(result, allow_nan=False, indent=2)+"\n")
