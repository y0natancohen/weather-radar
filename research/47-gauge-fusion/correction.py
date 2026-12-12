"""Exploratory Coast residual models trained on earlier-only incumbent predictions."""

import argparse
import json

import numpy as np
from experiment import HERE, assemble
from features47 import Network
from panel import CLOCK
from results import verify
from scipy.optimize import minimize
from scipy.special import expit, logit


def data(net, split, ref):
    x, fields, r = assemble(net, split, [net.sites.index("coast")], (), "full")
    keys = {(CLOCK[t] * 60, h): i for i, (t, _, h, *_) in enumerate(r)}
    period = {"select": "selection", "test": "confirmation", "train": "train"}[split]
    indices = np.flatnonzero((ref["split"] == period) & ref["active"])
    paired = [
        (keys[k], j)
        for j in indices
        if (k := (ref["issue"][j], ref["lead"][j])) in keys
    ]
    i, j = np.asarray(paired).T
    np.testing.assert_equal(r[i, 3], ref["y"][j] > 0)
    return x[i], fields, r[i], 1 - ref["reference"][j, 0]


def design(packet, families):
    x, fields, r, p = packet
    keep = [n.split("_")[0] in families for n in fields]
    v = x[:, keep]
    return np.column_stack(
        (
            np.ones(len(r)),
            v,
            ~np.isfinite(v),
            logit(np.clip(p, 0.001, 0.999)),
            r[:, 2] / 60,
        )
    )


def fit_residual(x, y, p, ridge):
    mu = np.nan_to_num(np.nanmean(x, axis=0))
    sd = np.nan_to_num(np.nanstd(x, axis=0))
    sd[sd < 0.00001] = 1
    mu[0] = 0
    z = np.nan_to_num((x - mu) / sd).clip(-8, 8)
    offset = logit(np.clip(p, 1e-6, 1 - 1e-6))

    def objective(w):
        a = offset + z @ w
        return np.mean(np.logaddexp(0, a) - y * a) + ridge * (w @ w) / 2, z.T @ (
            expit(a) - y
        ) / len(y) + ridge * w

    res = minimize(objective, np.zeros(z.shape[1]), jac=True, method="L-BFGS-B")
    if not res.success:
        raise RuntimeError(res.message)
    return mu, sd, res.x


def corrected(x, p, params):
    mu, sd, w = params
    return expit(
        logit(np.clip(p, 1e-6, 1 - 1e-6)) + np.nan_to_num((x - mu) / sd).clip(-8, 8) @ w
    )


def main(archive):
    net = Network()
    with np.load(archive) as a:
        ref = {
            k: a[k]
            for k in ("split", "active", "reference", "y", "issue", "lead", "prev_y")
        }
    train, select, test = (data(net, s, ref) for s in ("train", "select", "test"))

    def metric(d, p):
        r = d[2]
        return verify(r, p, d[3], np.ones(len(r), bool))

    selection = {"unchanged": metric(select, select[3])["model"]}
    choices = {}
    for label, families in {
        "calibration": set(),
        "gauge": {"local", "peer", "geom"},
        "motion_gauge": {"sector", "local", "peer", "geom"},
        "all": {f.split("_")[0] for f in train[1]},
    }.items():
        xt, xs = design(train, families), design(select, families)
        for ridge in (0.01, 0.1, 1.0):
            parms = fit_residual(xt, train[2][:, 3], train[3], ridge)
            raw = corrected(xs, select[3], parms)
            for weight in (0.25, 0.5, 1.0):
                key = f"{label}-{ridge}-{weight}"
                choices[key] = (families, parms, weight)
                selection[key] = metric(select, select[3] + weight * (raw - select[3]))[
                    "model"
                ]
    winner = min(
        (k for k in selection if not k.startswith("calibration-")), key=selection.get
    )
    comparison = {}
    for group in ("calibration", "gauge", "motion_gauge", "all"):
        key = min((k for k in choices if k.startswith(group + "-")), key=selection.get)
        families, params, weight = choices[key]
        prob = test[3] + weight * (
            corrected(design(test, families), test[3], params) - test[3]
        )
        cell = metric(test, prob)
        cell["incumbent"] = cell.pop("radar")
        comparison[group] = {"choice": key, "score": cell}
    p = test[3]
    if winner != "unchanged":
        families, params, weight = choices[winner]
        p = p + weight * (corrected(design(test, families), p, params) - p)
        artifact = {
            "choice": winner,
            "families": sorted(families),
            "fields": train[1],
            "mean": params[0].tolist(),
            "scale": params[1].tolist(),
            "coefficients": params[2].tolist(),
            "weight": weight,
            "gate": "phase46 active",
            "base": "phase43 frozen wet probability",
            "leads": [15, 30, 60],
        }
        (HERE / "coast-correction-fit.json").write_text(
            json.dumps(artifact, indent=2) + "\n"
        )
    by_lead = {
        int(h): verify(test[2], p, test[3], test[2][:, 2] == h)
        for h in np.unique(test[2][:, 2])
    }
    for cell in by_lead.values():
        cell["incumbent"] = cell.pop("radar")
    previous = {
        (t, h): v
        for t, h, v in zip(ref["issue"], ref["lead"], ref["prev_y"], strict=True)
    }
    was_wet = np.array([previous[CLOCK[t] * 60, h] > 0 for t, _, h, *_ in test[2]])
    wet = test[2][:, 3] > 0
    transitions = {}
    for name, mask in (
        ("onset", wet & ~was_wet),
        ("continuing", wet & was_wet),
        ("cessation", ~wet & was_wet),
        ("active_dry", ~wet & ~was_wet),
    ):
        y = wet[mask]
        transitions[name] = {
            "cases": int(mask.sum()),
            "mean_probability": float(p[mask].mean()),
            "incumbent_probability": float(test[3][mask].mean()),
            "model_brier": float(np.mean((p[mask] - y) ** 2)),
            "incumbent_brier": float(np.mean((test[3][mask] - y) ** 2)),
        }
    result = metric(test, p)
    result["incumbent"] = result.pop("radar")
    (HERE / "corrections.json").write_text(
        json.dumps(
            {
                "selection": selection,
                "choice": winner,
                "confirmation": result,
                "by_lead": by_lead,
                "controls": comparison,
                "transitions": transitions,
                "train_cases": len(train[2]),
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive")
    main(parser.parse_args().archive)
