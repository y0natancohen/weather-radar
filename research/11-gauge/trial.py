"""Calibrate frozen radar growth using gauge history available under a stated reporting delay."""
from datetime import UTC, datetime, timedelta
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "08-point"))
from curves import LEADS, read_rows
from mixtures import base
from judge_point import ZONE, gain_intervals
from observations import load_minutes

MINUTE = timedelta(minutes=1)
FAMILIES = {
    "fraction": [0],
    "timing": [0, 1, 2, 3],
    "timing_radar": [0, 1, 2, 3, 4],
}


def issue_time(scan):
    return datetime.strptime(scan, "%Y%m%d%H%M").replace(tzinfo=ZONE).astimezone(UTC) + 10 * MINUTE


def matrix(rows, observations, delay):
    if delay < 0:
        raise ValueError("Reporting delay must be nonnegative")
    history = {}
    for scan in {r["scan"] for r in rows}:
        cutoff = issue_time(scan) - delay * MINUTE
        values = [observations.get(cutoff - i * MINUTE) for i in range(60)]
        if None in values:
            history[scan] = None
            continue
        wet = np.flatnonzero(np.asarray(values) > 0)
        recent = np.exp(-wet[0] / 10) if len(wet) else 0.
        cadence = recent * np.exp(-(wet[1] - wet[0]) / 5) if len(wet) >= 2 else 0.
        history[scan] = (np.sqrt(np.mean(np.asarray(values[:30]) > 0)), recent, cadence,
                         np.sqrt(np.mean(values[:10])) )
    X = np.zeros((len(rows), 5))
    supported = np.zeros(len(rows), dtype=bool)
    for i, r in enumerate(rows):
        hist = history[r["scan"]]
        if hist is not None:
            supported[i] = True
            X[i, :4] = hist
            X[i, 4] = hist[1] * float(r["growth"])
    return X, supported


def fit(X, rows, family):
    columns = FAMILIES[family]
    X = X[:, columns]
    w = np.asarray([r["w"] for r in rows], dtype=float)
    w /= w.sum()
    y = np.asarray([r["y"] for r in rows])
    offset = logit(base(rows, "finalist"))

    def objective(beta):
        p = expit(offset + X @ beta)
        err = p - y
        return (w @ (err**2) + .0002 * (beta @ beta),
                2 * X.T @ (w * err * p * (1-p)) + .0004 * beta)

    opt = minimize(objective, np.zeros(len(columns)), jac=True, method="L-BFGS-B",
                   bounds=[(-3., 3.)] * len(columns), options={"ftol": 1e-15, "gtol": 1e-9})
    if not opt.success:
        raise RuntimeError(opt.message)
    return opt.x.tolist()


def forecast(X, rows, betas, family):
    offsets = np.array([betas[str(r["horizon"])] for r in rows])
    growth = base(rows, "finalist")
    shift = np.sum(X[:, FAMILIES[family]] * offsets, axis=1)
    return np.where(shift == 0, growth, expit(logit(growth) + shift))


def predict(rows, lock, observations, delay=10, family=None):
    family = lock["winner"] if family is None else family
    X, _ = matrix(rows, observations, delay)
    return forecast(X, rows, lock["models"][family], family)


def brier(rows, p):
    y = np.asarray([r["y"] for r in rows])
    return float(np.average((y-p)**2, weights=[r["w"] for r in rows]))


def fit_all(rows, X, family):
    horizon = np.asarray([r["horizon"] for r in rows])
    return {str(h): fit(X[horizon == h], [r for r in rows if r["horizon"] == h], family)
            for h in LEADS}


def load(split):
    rows = read_rows(split)
    expected = json.loads((HERE.parent / "07-point" / f"{split}-supported.json").read_text())
    if sorted((r["scan"], r["horizon"]) for r in rows) != sorted(
            (scan, lead) for scan in expected for lead in LEADS):
        raise ValueError(f"Incomplete {split}")
    return rows


def evaluate(rows, predictions, supported, observations):
    y = np.asarray([r["y"] for r in rows])
    w = np.asarray([r["w"] for r in rows], dtype=float)
    targets = [issue_time(r["scan"]) + r["horizon"]*MINUTE for r in rows]
    if any(int(observations[t] > 0) != wet for t, wet in zip(targets, y)):
        raise ValueError("Target mismatch")
    days = [t.astimezone(ZONE).date() for t in targets]
    first_day = min(days)
    blocks = [(d - first_day).days//2 for d in days]
    groups = np.asarray(blocks)
    onset = np.asarray([bool(wet) and all(observations.get(t-j*MINUTE) == 0 for j in range(1,31))
                        for t, wet in zip(targets, y)])
    loss = {key: (p-y)**2 for key,p in predictions.items()}
    summary = {}
    for key,p in predictions.items():
        summary[key] = dict(brier=float(np.average(loss[key], weights=w)),
                            nll=float(np.average(-np.log(np.where(y,p,1-p)), weights=w)),
                            mean_p=float(np.average(p, weights=w)),
                            wet_contribution=float(np.average(y*loss[key], weights=w)),
                            dry_contribution=float(np.average((1-y)*loss[key], weights=w)),
                            onset_brier=float(np.average(loss[key][onset], weights=w[onset])) if onset.any() else None)
    sums = np.column_stack([w, w*loss["growth"], w*loss["live"], w*loss["challenger"]])
    stats = gain_intervals([np.vstack([sums[groups==g].sum(axis=0) for g in range(max(blocks)+1)])])
    delta = w*(loss["growth"]-loss["challenger"])
    extremes = {}
    for key, index in [("largest_gain", np.argmax(delta)), ("largest_loss", np.argmin(delta))]:
        t = targets[index]
        extremes[key] = dict(target=t.astimezone(ZONE).isoformat(), scan=rows[index]["scan"],
                             y=int(y[index]), weight=float(w[index]),
                             growth=float(predictions["growth"][index]),
                             challenger=float(predictions["challenger"][index]),
                             gauge_trace=[observations.get(t+j*MINUTE) for j in range(-5,6)])
    return dict(n=len(y), wet=int(y.sum()), n_supported=int(supported.sum()), n_onset=int(onset.sum()),
                wet_days=len({d for d, wet in zip(days,y) if wet}), observed=float(np.average(y,weights=w)),
                scores=summary, gain_vs_growth=stats["reference"], gain_vs_live=stats["climatology"], cases=extremes)


def main():
    obs = load_minutes(HERE.parent / "07-point/cache/gauge")
    old, recent = load("train_old"), load("train")
    old_X, _ = matrix(old, obs, 10)
    recent_X, _ = matrix(recent, obs, 10)
    validation = [r for r in recent if r["horizon"] == 15]
    which = np.array([r["horizon"] == 15 for r in recent])
    scores = {}
    models = {}
    for family in FAMILIES:
        coefficients = fit_all(old, old_X, family)
        scores[family] = brier(validation, forecast(recent_X[which], validation, coefficients, family))
        models[family] = fit_all(old + recent, np.vstack([old_X, recent_X]), family)
    winner = min(scores, key=scores.__getitem__)
    lock = dict(winner=winner, models=models, development=scores,
                development_growth=brier(validation, base(validation, "finalist")),
                development_live=brier(validation, base(validation, "reference")), issue_age=10,
                gauge_delay=10, history_minutes=60, primary_horizon=15)
    lock_file = HERE / "lock.json"
    if lock_file.exists() and json.loads(lock_file.read_text()) != lock:
        raise ValueError("Existing lock differs")
    lock_file.write_text(json.dumps(lock, indent=2)+"\n")
    selection = load("selection")
    output = {}
    for delay in (10, 0, 20, 40):
        X, usable = matrix(selection, obs, delay)
        output[delay] = {}
        for h in LEADS:
            rows = [r for r in selection if r["horizon"] == h]
            which = np.array([r["horizon"] == h for r in selection])
            predictions = dict(growth=base(rows,"finalist"), live=base(rows,"reference"),
                               fraction=forecast(X[which], rows, models["fraction"], "fraction"),
                               challenger=forecast(X[which], rows, models[winner], winner))
            output[delay][h] = evaluate(rows,predictions,usable[which],obs)
    (HERE / "selection.json").write_text(json.dumps(output, indent=2)+"\n")


if __name__ == "__main__":
    main()
