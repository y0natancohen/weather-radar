"""Use projected radar echo change to gate delayed coastal-gauge evidence."""
import importlib.util
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "11-gauge"
spec = importlib.util.spec_from_file_location("gauge_timing", PREVIOUS / "trial.py")
gauge = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gauge)

COLUMNS = ("fraction", "trend", "flat_or_rising", "no_sharp_drop", "interaction")
FAMILIES = {
    "gauge_only": ("fraction",),
    "radar_only": ("trend",),
    "flat_or_rising": ("flat_or_rising",),
    "no_sharp_drop": ("no_sharp_drop",),
    "signed_interaction": ("fraction", "interaction"),
    "radar_and_interaction": ("fraction", "trend", "interaction"),
}
CHALLENGERS = ("flat_or_rising", "no_sharp_drop", "signed_interaction", "radar_and_interaction")


def matrix(rows, observations, delay):
    history, available = gauge.matrix(rows, observations, delay)
    fraction = history[:, 0]
    delta = np.array([float(r["growth"]) - float(r["lag5"]) for r in rows])
    trend = np.clip(5 * delta, -1., 1.)
    features = np.column_stack([fraction, trend, fraction * (delta >= 0),
                                fraction * (delta >= -.05), fraction * trend])
    return features, available


def design(X, family):
    return X[:, [COLUMNS.index(name) for name in FAMILIES[family]]]


def fit(X, rows, family):
    X = design(X, family)
    y = np.array([r["y"] for r in rows])
    w = np.array([r["w"] for r in rows], dtype=float)
    w /= w.sum()
    offset = logit(gauge.base(rows, "finalist"))

    def objective(beta):
        p = expit(offset + X @ beta)
        error = p-y
        return (w @ (error**2) + .0002*(beta @ beta),
                2*X.T @ (w*error*p*(1-p)) + .0004*beta)

    opt = minimize(objective, np.zeros(X.shape[1]), method="L-BFGS-B", jac=True,
                   bounds=[(-3., 3.)] * X.shape[1], options={"ftol": 1e-15, "gtol": 1e-9})
    if not opt.success:
        raise ValueError(opt.message)
    return opt.x.tolist()


def forecast(X, rows, params, family):
    beta = np.asarray([params[str(r["horizon"])] for r in rows])
    offset = np.sum(design(X, family) * beta, axis=1)
    growth = gauge.base(rows, "finalist")
    return np.where(offset == 0., growth, expit(logit(growth) + offset))


def predict(rows, lock, observations, delay=20, family=None):
    family = lock["winner"] if family is None else family
    X, _ = matrix(rows, observations, delay)
    return forecast(X, rows, lock["models"][family], family)


def fit_all(X, rows, family):
    return {str(h): fit(X[[r["horizon"] == h for r in rows]],
                        [r for r in rows if r["horizon"] == h], family) for h in gauge.LEADS}


def run():
    obs = gauge.load_minutes(HERE.parent / "07-point/cache/gauge")
    old, recent = gauge.load("train_old"), gauge.load("train")
    old_x, _ = matrix(old, obs, 20)
    recent_x, _ = matrix(recent, obs, 20)
    primary = np.asarray([r["horizon"] == 15 for r in recent])
    validation = [r for r in recent if r["horizon"] == 15]
    scores = {}
    models = {}
    for family in FAMILIES:
        params = fit_all(old_x, old, family)
        scores[family] = gauge.brier(validation, forecast(recent_x[primary], validation, params, family))
        models[family] = fit_all(np.vstack([old_x, recent_x]), old+recent, family)
    winner = min(CHALLENGERS, key=scores.__getitem__)
    lock = dict(winner=winner, models=models, development=scores, gauge_delay=20, issue_age=10,
                development_growth=gauge.brier(validation, gauge.base(validation, "finalist")),
                primary_horizon=15, history_minutes=60)
    path = HERE / "lock.json"
    if path.exists() and json.loads(path.read_text()) != lock:
        raise ValueError("Existing departure lock differs")
    path.write_text(json.dumps(lock, indent=2) + "\n")
    rows = gauge.load("selection")
    prev = json.loads((PREVIOUS / "lock.json").read_text())
    output = {}
    for delay in (20, 40):
        X, supported = matrix(rows, obs, delay)
        result = {}
        for h in gauge.LEADS:
            subset = [r for r in rows if r["horizon"] == h]
            ix = [r["horizon"] == h for r in rows]
            preds = {name: forecast(X[ix], subset, models[name], name)
                     for name in ("radar_only", "gauge_only")}
            preds.update(growth=gauge.base(subset, "finalist"), live=gauge.base(subset, "reference"),
                         previous_fraction=forecast(X[ix], subset, prev["models"]["fraction"], "gauge_only"),
                         challenger=forecast(X[ix], subset, models[winner], winner))
            metrics = gauge.evaluate(subset, preds, supported[ix], obs)
            for case in metrics["cases"].values():
                i = next(i for i, r in enumerate(subset) if r["scan"] == case["scan"])
                row = subset[i]
                case.update(growth_raw=row["growth"], lag5_raw=row["lag5"],
                            fraction_wet_prior_30_minutes=float(X[ix][i,0]**2),
                            complete_history=bool(supported[ix][i]))
            result[str(h)] = metrics
        output[str(delay)] = result
    (HERE / "selection.json").write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    run()
