"""Radar-only monotone calibration tournament for exact-minute coastal rain."""

import csv
import gzip
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import isotonic_regression, minimize
from scipy.special import expit

HERE = Path(__file__).resolve().parent
POINT = HERE.parent / "07-point"
sys.path.insert(0, str(POINT))
from tournament import fit_one, spec
from observations import CACHE as GAUGES

LEADS = (5, 10, 15, 30, 60)
RADAR = ("live", "growth", "spatial", "max5", "lag5")
CENTERS = np.array([0, 0.025, 0.075, 0.15, 0.3, 0.5, 0.7, 0.9, 1.0])


def read_rows(split):
    # All three periods lie entirely within standard time; only open gauge files for this split.
    design = json.loads((POINT / (split + "-design.json")).read_text())["weights"]
    first, last = min(design), max(design)
    upper = (datetime.strptime(last, "%Y%m%d%H%M") + timedelta(minutes=70)).strftime(
        "%Y%m%d%H%M"
    )
    labels = {}
    for path in sorted(GAUGES.glob("minute-????????????-????????????.json.gz")):
        lo, hi = path.name[7:19], path.name[20:32]
        if hi < first or lo > upper:
            continue
        for r in json.load(gzip.open(path, "rt"))["data"]["records"]:
            assert r["sid"] == "299"
            if r["Rain_1_min"] is None:
                continue
            t = datetime.fromisoformat(r["orig_winter_date"]).replace(tzinfo=None)
            wet = int(r["Rain_1_min"] > 0)
            if t in labels and labels[t] != wet:
                raise ValueError(t)
            labels[t] = wet
    out = []
    with gzip.open(POINT / (split + "-features.csv.gz"), "rt") as f:
        for r in csv.DictReader(f):
            t = datetime.strptime(r["scan"], "%Y%m%d%H%M")
            lead = int(r["scan_lead"])
            if lead - 10 not in LEADS:
                continue
            out.append(
                dict(
                    scan=r["scan"],
                    horizon=lead - 10,
                    w=design[r["scan"]],
                    y=labels[t + timedelta(minutes=lead)],
                    **{k: float(r[k]) for k in RADAR},
                )
            )
    return out


def arrays(rows, mix):
    return sum(float(w) * np.array([r[k] for r in rows]) for k, w in mix.items())


def logistic(x, model):
    return expit(
        model["beta"][0]
        + model["beta"][1]
        * np.clip((x - model["mean"][0]) / model["scale"][0], -10, 10)
    )


def fit_curve(x, y, w, prior, strategy):
    if strategy["kind"] == "baseline":
        return {}
    if strategy["kind"] == "beta":
        z = np.clip(x, 0.0001, 0.9999)
        X = np.column_stack((np.ones(len(x)), np.log(z), -np.log1p(-z)))
        weight = w * len(y) / w.sum()
        alpha = strategy["shrink"]

        def loss(beta):
            logodds = X @ beta
            v = weight @ (
                np.logaddexp(0, logodds) - y * logodds
            ) + 0.5 * alpha * np.dot(beta[1:], beta[1:])
            d = X.T @ (weight * (expit(logodds) - y))
            d[1:] += alpha * beta[1:]
            return v, d

        optimum = minimize(
            loss,
            [-3.0, 0.2, 0.2],
            jac=True,
            bounds=[(-18, 6), (0, 20), (0, 20)],
            method="L-BFGS-B",
        )
        if not optimum.success:
            raise RuntimeError(optimum.message)
        return {"coefficients": optimum.x.tolist()}
    knots = CENTERS if strategy["kind"] == "soft" else np.linspace(0, 1, 6)
    # Bilinear membership avoids discontinuities at a rain-score bin edge.
    membership = np.array([np.interp(x, knots, row) for row in np.eye(len(knots))])
    count = membership @ w
    mass = membership @ (w * y)
    smooth = strategy["shrink"]
    levels = (mass + smooth * logistic(knots, prior)) / (count + smooth)
    return {
        "knots": knots.tolist(),
        "levels": isotonic_regression(levels, weights=count + smooth).x.tolist(),
    }


def model_for(rows, strategy):
    maps = {}
    x = arrays(rows, strategy["mix"])
    horizon = np.array([r["horizon"] for r in rows])
    for h in LEADS:
        mask = horizon == h
        subset = [
            dict(features={"growth": r["growth"]}, w=r["w"], y=r["y"])
            for r in rows
            if r["horizon"] == h
        ]
        prior = fit_one(subset, spec("growth", ["growth"]))
        pool = np.where(
            mask, 1.0, strategy["pool"] * np.exp(-np.abs(np.log(horizon / h)))
        )
        index = pool > 0
        w = np.array([r["w"] for r in rows]) * pool
        y = np.array([r["y"] for r in rows])
        maps[str(h)] = {"prior": prior} | fit_curve(
            x[index], y[index], w[index], prior, strategy
        )
    return {"strategy": strategy, "maps": maps}


def predict(rows, lock):
    """Use the frozen selection winner on age-10, lead-specific point features."""
    model = lock["model"] if "model" in lock else lock
    strategy = model["strategy"]
    x = arrays(rows, strategy["mix"])
    g = arrays(rows, {"growth": 1})
    hs = np.array([int(r["horizon"]) for r in rows])
    p = np.empty(len(rows))
    if not set(hs).issubset(LEADS):
        raise ValueError("Unsupported horizon")
    for h in np.unique(hs):
        v = model["maps"][str(h)]
        ix = hs == h
        scalar = x[ix]
        base = logistic(g[ix], v["prior"])
        if strategy["kind"] == "baseline":
            new = base
        elif strategy["kind"] == "beta":
            z = np.clip(scalar, 0.0001, 0.9999)
            b = v["coefficients"]
            new = expit(b[0] + b[1] * np.log(z) - b[2] * np.log1p(-z))
        else:
            new = np.interp(scalar, v["knots"], v["levels"])
        p[ix] = base + strategy["blend"] * (new - base)
    return p


def scores(rows, model):
    h = np.array([r["horizon"] for r in rows])
    w = np.array([r["w"] for r in rows])
    y = np.array([r["y"] for r in rows], dtype=bool)
    p = predict(rows, model)
    err = (y - p) ** 2
    out = {}
    for l in LEADS:
        ix = h == l
        val = {
            "brier": np.average(err[ix], weights=w[ix]),
            "log_loss": np.average(
                -np.log(np.where(y[ix], p[ix], 1 - p[ix])), weights=w[ix]
            ),
        }
        for cond, tag in ((y, "wet"), (~y, "dry")):
            ii = np.where(ix & cond)[0]
            val[tag + "_loss"] = np.average(err[ii], weights=w[ii])
            j = ii[np.argmax(err[ii] * w[ii])]
            val["worst_" + tag] = {"scan": rows[j]["scan"], "p": p[j], "w": int(w[j])}
        out[str(l)] = val
    return out


def main():
    train = read_rows("train_old") + read_rows("train")
    fit = [r for r in train if r["scan"] < "202512142200"]
    val = [r for r in train if r["scan"] >= "202512150000"]

    def setup(name, kind="soft", shrink=40, pool=0.0, blend=1.0, mix=None):
        return dict(
            name=name,
            kind=kind,
            shrink=shrink,
            pool=pool,
            blend=blend,
            mix={"growth": 1.0} if mix is None else mix,
        )

    variants = [
        setup("incumbent", "baseline"),
        setup("beta", "beta", 1),
        setup("beta-strong-prior", "beta", 10),
        setup("six-knot", "coarse"),
        setup("nine-knot"),
        setup("weak-prior", shrink=5),
        setup("strong-prior", shrink=200),
        setup("pool-nearby", pool=0.25),
        setup("pool-all", pool=1.0),
        setup("spatial-mean", mix={"growth": 0.5, "spatial": 0.5}),
        setup("motion-sensitivity", mix={"growth": 0.75, "lag5": 0.25}),
        setup("neighborhood-tail", mix={"growth": 0.75, "max5": 0.25}),
    ]
    dev = []

    def check(s):
        dev.append(scores(val, model_for(fit, s)))

    for strategy in variants:
        check(strategy)
    top = min(range(1, len(dev)), key=lambda i: dev[i]["15"]["brier"])
    # Soften the internally selected model for high-variance wet and dry extremes.
    for fraction in (0.25, 0.5, 0.75):
        strategy = variants[top] | {
            "name": "shrink-winner-" + str(fraction),
            "blend": fraction,
        }
        variants.append(strategy)
        check(strategy)
    best = dev[top]["15"]
    tailmix = (
        {"max5": 0.12, "growth": 0.88}
        if best["wet_loss"] > best["dry_loss"]
        else {"spatial": 0.75, "growth": 0.25}
    )
    strategy = variants[top] | {
        "name": "error-directed-mixture",
        "mix": tailmix,
        "blend": 0.5,
    }
    variants.append(strategy)
    check(strategy)
    selection = read_rows("selection")
    models = [model_for(train, s) for s in variants]
    selected = [scores(selection, m) for m in models]
    winner = min(range(len(models)), key=lambda i: selected[i]["15"]["brier"])
    result = dict(
        utc=datetime.now(UTC).isoformat(),
        model=models[winner],
        rounds=[
            dict(variant=s, development=d, selection=v)
            for s, d, v in zip(variants, dev, selected)
        ],
    )
    (HERE / "curves-lock.json").write_text(
        json.dumps(result, indent=1, allow_nan=False)
    )
    print(variants[winner], selected[winner]["15"], selected[0]["15"])


if __name__ == "__main__":
    main()
