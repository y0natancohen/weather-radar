"""Development rounds, separate selection, and frozen point-probability replay."""

from collections import Counter
import argparse
import csv
import gzip
import hashlib
import json
from datetime import UTC, datetime, timedelta
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from observations import load_minutes
from panels import AGES, HERE, HORIZONS, MIN, TZ
from weather import weather_features

RADAR = (
    "live",
    "growth",
    "spatial",
    "max5",
    "lag5",
    "lag5_spatial",
    "sequence",
    "fusion",
)
OLD_LOCK = json.loads((HERE.parent / "06-fusion/surface/gauge15-lock.json").read_text())
OLD_BETA = np.array(OLD_LOCK["models"][OLD_LOCK["probability"]]["beta"])
ENV = {
    "stations": (
        "coast_rain30",
        "inland_rain30",
        "coast_rh",
        "pressure_trend60",
        "coast_wind_u",
        "coast_wind_v",
    ),
    "airport": (
        "metar_wet",
        "metar_low_ceiling",
        "metar_rh",
        "metar_pressure_change3h",
    ),
    "upper_air": ("sonde_rh850", "sonde_u850", "sonde_v850", "sonde_shear"),
    "gfs": ("gfs_land_rain", "gfs_sea_rain", "gfs_land_rh", "gfs_pressure_gradient"),
    "satellite": (
        "ir_local",
        "ir_west",
        "ir_trend",
        "wv_local",
        "lightning_region_fraction",
    ),
    "satellite_precipitation": ("hsaf_local", "hsaf_offshore", "rgb_blue_contrast"),
}


@lru_cache(maxsize=1)
def gauge():
    return load_minutes(HERE / "cache/gauge")


def records(split):
    weights = json.loads((HERE / (split + "-design.json")).read_text())["weights"]
    with gzip.open(HERE / (split + "-features.csv.gz"), "rt") as file:
        for row in csv.DictReader(file):
            scan = row["scan"]
            t = datetime.strptime(scan, "%Y%m%d%H%M").replace(tzinfo=TZ).astimezone(UTC)
            lead = int(row["scan_lead"])
            truth = gauge()[t + lead * MIN] > 0
            p = {k: float(row[k]) for k in RADAR}
            data = p | weather_features(scan)
            data["wide"] = np.sqrt(p["max5"])
            seasonal = 2 * np.pi * (t.timetuple().tm_yday - 1) / 365.25
            data["season_cos"] = np.cos(seasonal)
            data["season_sin"] = np.sin(seasonal)
            data["curve"] = p["spatial"] ** 2
            data["trend"] = p["growth"] - p["lag5"]
            old_inputs = np.clip(
                [
                    p["growth"],
                    p["spatial"],
                    p["max5"],
                    max(p["lag5"], p["growth"]),
                    0.5 * (p["lag5_spatial"] + p["spatial"]),
                ],
                0.01,
                0.99,
            )
            data["old_pool"] = float(
                expit(
                    OLD_BETA[0] + np.log(old_inputs / (1 - old_inputs)) @ OLD_BETA[1:]
                )
            )
            old = [gauge().get(t - j * MIN) for j in range(30, 60)]
            data["delayed_gauge"] = sum(old) if None not in old else np.nan
            data["edge_contrast"] = p["max5"] - p["spatial"]
            data["ground_support"] = data["delayed_gauge"] * p["spatial"]
            data["sustained_core"] = min(p["spatial"], p["lag5_spatial"])
            auxiliary = float(truth)
            if split.startswith("train"):
                around = [gauge().get(t + (lead + j) * MIN) for j in (-1, 1)]
                if None not in around:
                    auxiliary = 0.75 * truth + 0.125 * sum(v > 0 for v in around)
            for age in AGES:
                h = lead - age
                if h not in HORIZONS:
                    continue
                yield dict(
                    split=split,
                    scan=scan,
                    day=t.astimezone(TZ).date().isoformat(),
                    age=age,
                    horizon=h,
                    lead=lead,
                    y=int(truth),
                    auxiliary=auxiliary,
                    w=weights[scan],
                    features=data,
                )


def spec(name, columns, **kw):
    return (
        dict(
            name=name,
            columns=list(dict.fromkeys(columns)),
            penalty=0.3,
            shared=False,
            augment=False,
            recent=False,
            objective="log",
        )
        | kw
    )


def design(rows, s):
    cols = s["columns"]
    mat = np.array(
        [[r["features"][c] for c in cols] for r in rows], dtype=float
    ).reshape(len(rows), len(cols))
    if s["shared"]:
        leads = np.array([r["lead"] for r in rows])
        scale = np.log(leads / 25)
        mat = np.column_stack((mat, scale, scale * mat[:, 0]))
    return mat


def probability_tree(x, y, w, depth, parent):
    # Shrink terminal event rates because some leaves contain only one rainy day.
    rate = float((w @ y + 35 * parent) / (w.sum() + 35))
    best = None
    if depth > 0 and len(y) >= 60 and y.sum() >= 6:
        for j, column in enumerate(x.T):
            for edge in np.unique(np.quantile(column, [0.25, 0.5, 0.75, 0.9])):
                low = column <= edge
                if min(low.sum(), (~low).sum()) < 25:
                    continue
                a, b = w[low], w[~low]
                ra, rb = (a @ y[low]) / a.sum(), (b @ y[~low]) / b.sum()
                gain = a.sum() * b.sum() / w.sum() * (ra - rb) ** 2
                if best is None or gain > best[0]:
                    best = (gain, j, float(edge), low)
    if best is None or best[0] < 0.025:
        return {"p": rate}
    _, col, edge, low = best
    return dict(
        column=col,
        edge=edge,
        left=probability_tree(x[low], y[low], w[low], depth - 1, rate),
        right=probability_tree(x[~low], y[~low], w[~low], depth - 1, rate),
    )


def tree_values(x, node):
    if "p" in node:
        return np.full(len(x), node["p"])
    low = x[:, node["column"]] <= node["edge"]
    out = np.empty(len(x))
    out[low] = tree_values(x[low], node["left"])
    out[~low] = tree_values(x[~low], node["right"])
    return out


def fit_one(rows, s):
    X = design(rows, s)
    w = np.array([r["w"] for r in rows], float)
    y = np.array([r["y"] for r in rows])
    if s.get("neighbor_target", False):
        y = np.array([r["auxiliary"] for r in rows])
    if s.get("storm_balance", False):
        wet_per_day = Counter(r["day"] for r in rows if r["y"])
        w *= np.array([1 / np.sqrt(max(1, wet_per_day[r["day"]] / 10)) for r in rows])
    if s["objective"] == "monotone":
        # Fixed bins limit variance where only one storm supplies the highest radar scores.
        edges = [0.005, 0.05, 0.15, 0.3, 0.5, 0.7, 0.9]
        b = np.searchsorted(edges, X[:, 0], side="right")
        total = np.bincount(b, weights=w, minlength=8)
        wet = np.bincount(b, weights=w * y, minlength=8)
        prior = (w @ y + 0.5) / (w.sum() + 1)
        from scipy.optimize import isotonic_regression

        curve = isotonic_regression(
            (wet + 10 * prior) / (total + 10), weights=total + 10
        ).x
        return dict(edges=edges, curve=curve.tolist())
    if s["augment"]:
        # Neighbor blur approximates uncertainty in radar/gauge collocation. Labels stay at the same minute.
        augmented = [
            r | {"features": r["features"] | {"growth": r["features"]["spatial"]}}
            for r in rows
        ]
        X = np.vstack((X, design(augmented, s)))
        w = np.tile(w / 2, 2)
        y = np.tile(y, 2)
    finite = np.isfinite(X)
    denom = w @ finite
    mu = np.divide(
        w @ np.where(finite, X, 0), denom, out=np.zeros(X.shape[1]), where=denom > 0
    )
    X = np.where(finite, X, mu)
    if s["objective"] == "tree":
        return {
            "mean": mu.tolist(),
            "tree": probability_tree(X, y, w, 3, (w @ y + 0.5) / (w.sum() + 1)),
        }
    sigma = np.sqrt(np.average((X - mu) ** 2, weights=w, axis=0))
    sigma = np.where(sigma > 1e-5, sigma, 1.0)
    X = np.column_stack((np.ones(len(X)), np.clip((X - mu) / sigma, -10, 10)))
    # Weight likelihood on the sample-size scale, to keep regularization comparable across designs.
    w = w * len(rows) / w.sum()
    if s["shared"]:
        w = w / len(HORIZONS)
    initial = np.zeros(X.shape[1])
    rate = (w @ y + 0.5) / (w.sum() + 1)
    initial[0] = np.log(rate / (1 - rate))

    def objective(beta):
        z = X @ beta
        p = expit(z)
        if s["objective"] == "brier":
            error = p - y
            loss = w @ (error**2)
            grad = X.T @ (w * 2 * error * p * (1 - p))
        else:
            loss = w @ (np.logaddexp(0, z) - y * z)
            grad = X.T @ (w * (p - y))
        loss += 0.5 * s["penalty"] * np.dot(beta[1:], beta[1:])
        grad[1:] += s["penalty"] * beta[1:]
        return loss, grad

    res = minimize(
        objective,
        initial,
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 500, "ftol": 1e-12},
    )
    if not res.success:
        raise RuntimeError(res.message)
    return dict(mean=mu.tolist(), scale=sigma.tolist(), beta=res.x.tolist())


def fit(rows, s):
    main = [r for r in rows if not s["recent"] or r["split"] == "train"]
    if s["shared"]:
        # The two simulated issue times can describe the same scan, lead, and gauge minute.
        unique = {(r["scan"], r["lead"]): r for r in main}
        maps = {"all": fit_one(list(unique.values()), s)}
    else:
        maps = {
            f"{a}/{h}": fit_one(
                [r for r in main if r["horizon"] == h and r["age"] == a], s
            )
            for a in AGES
            for h in HORIZONS
        }
    return {"spec": s, "maps": maps}


def predict(rows, model):
    s = model["spec"]
    result = np.empty(len(rows))
    keys = np.array([f"{r['age']}/{r['horizon']}" for r in rows])
    for key, v in model["maps"].items():
        ix = np.arange(len(rows)) if key == "all" else np.where(keys == key)[0]
        if len(ix) == 0:
            continue
        x = design([rows[i] for i in ix], s)
        if s["objective"] == "tree":
            result[ix] = tree_values(np.where(np.isfinite(x), x, v["mean"]), v["tree"])
            continue
        if s["objective"] == "monotone":
            result[ix] = np.array(v["curve"])[
                np.searchsorted(v["edges"], x[:, 0], side="right")
            ]
            continue
        mu = np.array(v["mean"])
        scale = np.array(v["scale"])
        x = np.clip((np.where(np.isfinite(x), x, mu) - mu) / scale, -10, 10)
        result[ix] = expit(v["beta"][0] + x @ v["beta"][1:])
    return result


def diagnostics(rows, p):
    y = np.array([r["y"] for r in rows])
    w = np.array([r["w"] for r in rows])
    err = (p - y) ** 2
    total = w.sum()
    days = sorted({r["day"] for r in rows})
    daily = {}
    for d in days:
        ix = [i for i, r in enumerate(rows) if r["day"] == d]
        daily[d] = round(float(w[ix] @ err[ix]), 5)
    ranking = np.argsort(w * err)[::-1]
    worst = [
        dict(
            scan=rows[i]["scan"],
            y=int(y[i]),
            p=round(float(p[i]), 4),
            w=int(w[i]),
            growth=round(rows[i]["features"]["growth"], 4),
            previous=round(rows[i]["features"]["lag5"], 4),
        )
        for i in ranking[:3]
    ]
    return dict(
        worst_cases=worst,
        brier=float(w @ err / total),
        wet_error=float(w @ (err * y) / total),
        dry_error=float(w @ (err * (1 - y)) / total),
        log_loss=float(
            -np.average(
                y * np.log(np.clip(p, 1e-12, 1))
                + (1 - y) * np.log(np.clip(1 - p, 1e-12, 1)),
                weights=w,
            )
        ),
        wet=int(y.sum()),
        worst_day=max(daily, key=daily.get),
    )


def board(rows, p):
    return {
        str(h): diagnostics(
            [r for r in rows if r["horizon"] == h], p[[r["horizon"] == h for r in rows]]
        )
        for h in HORIZONS
    }


def train(development_only=False):
    data = list(records("train_old")) + list(records("train"))
    # Last week of each training period is withheld for iterative development; exclude boundary-crossing target times.
    cut = {"train": "2025-12-15", "train_old": "2024-12-29"}

    def side(r):
        t = datetime.strptime(r["scan"], "%Y%m%d%H%M")
        d = datetime.fromisoformat(cut[r["split"]])
        if t >= d:
            return "hold"
        if t + timedelta(minutes=70) < d:
            return "fit"
        return "gap"

    fitting = [r for r in data if side(r) == "fit"]
    validation = [r for r in data if side(r) == "hold" and r["age"] == 10]
    history = []
    candidates = []
    best = None

    def trial(s):
        nonlocal best
        trained = fit(fitting, s)
        p = predict(validation, trained)
        scores = board(validation, p)
        improved = best is None or scores["15"]["brier"] < best[0]
        if improved:
            best = (scores["15"]["brier"], s)
        history.append(
            dict(
                round=len(history) + 1,
                spec=s,
                development=scores,
                development_leader=best[1]["name"],
            )
        )
        candidates.append(s)

    trial(spec("calibrated_live", ["live"]))
    trial(spec("growth", ["growth"]))
    trial(spec("spatial_smoothing", ["spatial", "max5"]))
    trial(spec("timing_and_edge", ["growth", "spatial", "lag5_spatial", "trend"]))
    trial(spec("sequence_tracking", ["sequence", "growth", "trend"]))
    trial(spec("multi_source_field", ["fusion", "spatial"]))
    trial(spec("retarget_five_minute_probability", ["old_pool"]))

    def change(name, extra=(), **overrides):
        s = best[1]
        trial(
            s
            | dict(name=name, columns=list(dict.fromkeys(s["columns"] + list(extra))))
            | overrides
        )

    change("shared_across_leads", shared=True)
    change("newest_winter_only", recent=True)
    change("spatial_augmentation", ["growth"], augment=True)
    change("nonlinear_intensity", ["curve", "wide"])
    change("regularized_brier_fit", objective="brier", penalty=0.03)
    for family, cols in ENV.items():
        change(family, cols)
    change("delayed_local_gauge", ["delayed_gauge"])
    # Only the fitted logistic family participates in feature-building rounds.
    change("seasonal_base_rate", ["season_cos", "season_sin"])
    adaptive_parent = best
    trial(
        spec(
            "shrunken_probability_tree",
            [
                "growth",
                "spatial",
                "max5",
                "lag5",
                "delayed_gauge",
                "coast_rh",
                "gfs_land_rain",
            ],
            objective="tree",
            shared=True,
        )
    )
    trial(spec("monotone_neighborhood_probability", ["spatial"], objective="monotone"))
    monotone_result = best
    best = adaptive_parent
    last = history[-2]["development"]["15"]
    if last["wet_error"] > last["dry_error"]:
        change(
            "recover_low_echo_wet_minutes",
            ["wide", "lag5", "delayed_gauge"],
            penalty=0.08,
        )
    else:
        change("shrink_high_risk_dry_predictions", penalty=2.0)
    change(
        "edge_and_gauge_agreement",
        ["edge_contrast", "ground_support", "sustained_core"],
    )
    change("adjacent_minute_training", neighbor_target=True)
    change("storm_balanced_training", storm_balance=True, recent=False)
    change("conservative_regularization", penalty=2.5)
    if monotone_result[0] < best[0]:
        history[-1]["development_leader"] = monotone_result[1]["name"]
    (HERE / "development.json").write_text(
        json.dumps(history, indent=1, allow_nan=False)
    )
    if development_only:
        return
    selection = [r for r in records("selection") if r["age"] == 10]
    models = {}
    results = {}
    for s in candidates + [spec("climatology", [])]:
        model = fit(data, s)
        models[s["name"]] = model
        results[s["name"]] = board(selection, predict(selection, model))
    winner = min(
        [s["name"] for s in candidates], key=lambda name: results[name]["15"]["brier"]
    )
    locked_files = [
        "REGISTER.md",
        "tournament.py",
        "panels.py",
        "observations.py",
        "predictors.py",
        "weather.py",
    ] + [
        split + suffix
        for split in ("train", "train_old", "selection")
        for suffix in ("-design.json", "-features.csv.gz")
    ]
    hashes = {
        n: hashlib.sha256((HERE / n).read_bytes()).hexdigest() for n in locked_files
    }
    lock = dict(
        frozen_at=datetime.now(UTC).isoformat(),
        sha256=hashes,
        winner=winner,
        reference=models["calibrated_live"],
        climatology=models["climatology"],
        finalist=models[winner],
        scores=results,
    )
    for name in ("live", "growth", "old_pool"):
        pr = np.array([r["features"][name] for r in selection])
        results["unaltered_" + name] = board(selection, pr)
    (HERE / "lock.json").write_text(json.dumps(lock, indent=1, allow_nan=False))
    print("Locked", winner, "after", len(history), "rounds", flush=True)


def replay():
    lock = json.loads((HERE / "lock.json").read_text())
    for name, digest in lock["sha256"].items():
        if hashlib.sha256((HERE / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Changed after lock: {name}")
    with gzip.open(HERE / "predictions.csv.gz", "wt") as f:
        keys = ("split", "scan", "age", "horizon", "y", "w", "model", "p")
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for split in ("selection", "february", "november"):
            rows = list(records(split))
            for name in ("climatology", "reference", "finalist"):
                probs = predict(rows, lock[name])
                for r, p in zip(rows, probs):
                    writer.writerow({k: r[k] for k in keys[:6]} | dict(model=name, p=p))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("development", "train", "replay"))
    stage = parser.parse_args().stage
    if stage in ("development", "train"):
        train(stage == "development")
    else:
        replay()
