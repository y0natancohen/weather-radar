"""Evaluate radar intensity additions for a gauge minute 25 minutes after the scan."""

import csv
from datetime import datetime, timedelta
import gzip
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "08-point"))
from curves import read_rows
from judge_point import ZONE, gain_intervals
from observations import load_minutes
from mixtures import base

ARMS = {
    "upstream": ("rank",),
    "stationary": ("local_rank",),
    "conditional": ("conditional",),
    "upstream_and_stationary": ("rank", "local_rank"),
}


def read_features():
    out = {}
    with gzip.open(HERE / "features.csv.gz", "rt") as stream:
        for row in csv.DictReader(stream):
            key = (row["split"], row["scan"])
            if key in out or int(row["scan_lead"]) != 25:
                raise ValueError(key)
            out[key] = {k: float(row[k]) for k in ("live", "rank", "local_rank")}
    return out


def load(split, extracted):
    rows = [r for r in read_rows(split) if r["horizon"] == 15]
    expected = set(
        json.loads((HERE.parent / "07-point" / f"{split}-supported.json").read_text())
    )
    if {r["scan"] for r in rows} != expected or len(rows) != len(expected):
        raise ValueError(f"Baseline coverage differs from supported panel: {split}")
    observed = {s for k, s in extracted if k == split}
    if observed != expected:
        raise ValueError(
            f"{split}: {len(expected - observed)} missing, {len(observed - expected)} unexpected"
        )
    for r in rows:
        f = extracted[split, r["scan"]]
        r["rank"] = f["rank"]
        r["local_rank"] = f["local_rank"]
        # Damp the ratio in the near-empty echo fringe.
        r["conditional"] = f["rank"] / (0.1 + f["live"])
    return rows


def fit(rows, columns):
    X = np.asarray([[r[c] for c in columns] for r in rows])
    scale = np.maximum(np.percentile(X, 90, axis=0), 1.0)
    X = np.clip(X / scale, 0, 5)
    z = logit(base(rows, "finalist"))
    w = np.asarray([r["w"] for r in rows], float)
    w /= w.sum()
    y = np.asarray([r["y"] for r in rows])

    def objective(beta):
        p = expit(z + X @ beta)
        e = p - y
        return w @ (e * e) + 0.0002 * (beta @ beta), 2 * X.T @ (
            w * e * p * (1 - p)
        ) + 0.0004 * beta

    result = minimize(
        objective,
        np.zeros(len(columns)),
        jac=True,
        method="L-BFGS-B",
        bounds=[(-3, 3)] * len(columns),
        options=dict(ftol=1e-15, gtol=1e-10),
    )
    if not result.success:
        raise RuntimeError(result.message)
    return dict(columns=columns, scale=scale.tolist(), beta=result.x.tolist())


def predict(rows, model):
    X = np.asarray([[r[c] for c in model["columns"]] for r in rows])
    return expit(
        logit(base(rows, "finalist"))
        + np.clip(X / model["scale"], 0, 5) @ model["beta"]
    )


def score(rows, p):
    y = np.array([r["y"] for r in rows])
    w = np.array([r["w"] for r in rows])
    return float(np.average((p - y) ** 2, weights=w))


def compare(rows, p):
    y = np.array([r["y"] for r in rows])
    w = np.array([r["w"] for r in rows])
    incumbent = base(rows, "finalist")
    issue_reference = base(rows, "reference")
    day = [
        (datetime.strptime(r["scan"], "%Y%m%d%H%M") + timedelta(minutes=25)).date()
        for r in rows
    ]
    ordinals = np.array([(d - min(day)).days // 2 for d in day])
    sums = np.column_stack(
        [w, w * (incumbent - y) ** 2, w * (issue_reference - y) ** 2, w * (p - y) ** 2]
    )
    blocks = np.stack(
        [sums[ordinals == b].sum(axis=0) for b in range(max(ordinals) + 1)]
    )
    result = gain_intervals([blocks])
    delta = (incumbent - y) ** 2 - (p - y) ** 2
    gauges = load_minutes(HERE.parent / "07-point" / "cache/gauge")

    def case(index):
        i = int(index)
        r = rows[i]
        target = datetime.strptime(r["scan"], "%Y%m%d%H%M").replace(
            tzinfo=ZONE
        ) + timedelta(minutes=25)
        gauge_trace = {}
        for minutes in range(-5, 6):
            reading = gauges.get(target + timedelta(minutes=minutes))
            gauge_trace[str(minutes)] = reading
        return dict(
            scan=r["scan"],
            target=target.isoformat(),
            observation=int(y[i]),
            weight=float(w[i]),
            challenger=float(p[i]),
            incumbent=float(incumbent[i]),
            rank=r["rank"],
            local_rank=r["local_rank"],
            gauge_mm_by_minute_offset=gauge_trace,
        )

    probabilities = {"challenger": p, "incumbent": incumbent, "live": issue_reference}
    logloss = {
        name: -np.log(np.where(y, pred, 1 - pred))
        for name, pred in probabilities.items()
    }
    ordered_losses = np.column_stack(
        [w, w * logloss["incumbent"], w * logloss["live"], w * logloss["challenger"]]
    )
    loss_blocks = np.stack(
        [ordered_losses[ordinals == b].sum(axis=0) for b in range(max(ordinals) + 1)]
    )
    paired_loss = gain_intervals([loss_blocks])["reference"]
    return dict(
        wet_days=len({d for d, rainy in zip(day, y) if rainy}),
        observed_rate=float(np.average(y, weights=w)),
        mean_forecast={
            name: float(np.average(pred, weights=w))
            for name, pred in probabilities.items()
        },
        nll={
            name: float(np.average(loss, weights=w)) for name, loss in logloss.items()
        },
        nll_gain_vs_incumbent=paired_loss["brier_gain"],
        nll_gain_vs_incumbent_ci=paired_loss["ci"],
        n=len(y),
        wet=int(y.sum()),
        missing_supported=0,
        brier=score(rows, p),
        incumbent_brier=score(rows, incumbent),
        live_brier=score(rows, issue_reference),
        incumbent_gain=result["reference"],
        live_gain=result["climatology"],
        weighted_wet_contribution=float(w @ (y * delta) / w.sum()),
        weighted_dry_contribution=float(w @ ((1 - y) * delta) / w.sum()),
        highest_probability_dry=case(np.argmax(np.where(y == 0, p, -1))),
        lowest_probability_wet=case(np.argmin(np.where(y == 1, p, 2))),
        largest_weighted_regression=case(np.argmin(w * delta)),
    )


def main():
    features = read_features()
    old = load("train_old", features)
    recent = load("train", features)
    development = {
        name: score(recent, predict(recent, fit(old, columns)))
        for name, columns in ARMS.items()
    }
    winner = min(development, key=development.__getitem__)
    locked = fit(old + recent, ARMS[winner])
    selection = load("selection", features)
    result = dict(
        development_brier=development,
        development_incumbent_brier=score(recent, base(recent, "finalist")),
        winner=winner,
        locked_model=locked,
        training_n=[len(old), len(recent)],
        selection=compare(selection, predict(selection, locked)),
    )
    (HERE / "scores.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
