"""Paired issue-block inference for the nine intermediate targets."""

from __future__ import annotations

import numpy as np
from models72 import ANCHOR, LEAD


def paired(d, risks, repeats=5000):
    _, idx = np.unique(d.group, return_inverse=True)
    groups = idx.max() + 1
    weight = d.weight[:, None] * (d.y >= 0)
    denom = np.zeros((groups, len(LEAD)))
    np.add.at(denom, idx, weight)
    if groups < 2 or np.any(denom.sum(0) <= 0):
        raise ValueError("Need multiple groups and support at every lead")
    numer = np.zeros((*denom.shape, risks.shape[-1]))
    np.add.at(numer, idx, weight[:, :, None] * risks)
    wet = np.unique(idx[np.any(d.label > 0, axis=1)])
    draws = np.random.default_rng(72).multinomial(
        groups, np.full(groups, 1 / groups), repeats
    )
    mass = draws @ denom
    if (mass == 0).any():
        raise ValueError("Resampled a lead with no outcomes")
    mean = (draws @ numer.reshape(groups, -1)).reshape(
        repeats, *numer.shape[1:]
    ) / mass[:, :, None]
    leave = (numer.sum(0) - numer[wet]) / (denom.sum(0) - denom[wet])[:, :, None]
    if not np.isfinite(leave).all() or not len(wet):
        raise ValueError("Insufficient wet groups")
    expand = lambda a: np.concatenate((a, a.mean(1, keepdims=True)), axis=1)
    boot = expand(mean)
    omitted = expand(leave)
    lo, hi = np.quantile(boot, [0.025, 0.975], axis=0)
    low, high = np.quantile(boot, [0.025 / len(LEAD), 1 - 0.025 / len(LEAD)], axis=0)
    return {"groups": int(groups), "wet_groups": len(wet), "draws": repeats}, {
        "low": lo,
        "high": hi,
        "low_adjusted": low,
        "high_adjusted": high,
        "omit_min": omitted.min(0),
        "omit_max": omitted.max(0),
    }


def score(d, predictions, masses, thresholds, inference):
    names = list(predictions)
    p = np.stack(list(predictions.values()), axis=-1)
    valid = d.y >= 0
    wet = d.y > 0
    w = d.weight[:, None] * valid
    if (w.sum(0) == 0).any():
        raise ValueError("No support for a lead")
    error = p - wet[:, :, None]
    loss = error**2
    base = loss[:, :, names.index("linear"), None]

    def average(a, weight=w):
        denom = weight.sum(0)[:, None]
        return np.divide(
            (a * weight[:, :, None]).sum(0),
            denom,
            out=np.full((len(LEAD), a.shape[2]), np.nan),
            where=denom > 0,
        )

    def divide(a, b):
        return np.divide(a, b, out=np.full(a.shape, np.nan), where=b > 0)

    cuts = np.array([thresholds[k] for k in names]).T
    signal = p >= cuts
    hit = (signal * (wet * w)[:, :, None]).sum(0)
    called = (signal * w[:, :, None]).sum(0)
    actual = (wet * w).sum(0)[:, None]
    metrics = {
        "brier": average(loss),
        "delta": average(loss - base),
        "unweighted": average(loss, valid),
        "bias": average(error),
        "log_loss": average(-np.log(np.where(wet[:, :, None], p, 1 - p).clip(1e-12))),
        "precision": divide(hit, called),
        "recall": divide(hit, actual),
        "f1": divide(2 * hit, called + actual),
        "threshold": cuts,
    }
    now = d.label[:, :1]
    sub = {
        "onset": (now == 0) & wet,
        "continuing": (now > 0) & wet,
        "clearing": (now > 0) & ~wet,
        "dry": (now == 0) & ~wet,
    }
    for name, mask in sub.items():
        metrics[name] = average(loss, w * mask)
    rps = {}
    truth = d.y[:, :, None] <= np.arange(4)
    for name, a in masses.items():
        cumulative = a.cumsum(2)[:, :, :4]
        rps[name] = average(((cumulative - truth) ** 2).mean(2, keepdims=True))[:, 0]
    metadata, uncertainty = {}, {}
    if inference:
        metadata, uncertainty = paired(d, loss - base)
    records = []
    for j, h in enumerate([*LEAD, "mean"]):
        for k, name in enumerate(names):
            record = {"lead": str(h), "method": name}
            for field, a in metrics.items():
                if h != "mean" or field != "threshold":
                    record[field] = a[j, k] if h != "mean" else a[:, k].mean()
            if name in rps:
                record["rps"] = rps[name][j] if h != "mean" else rps[name].mean()
            for field, a in uncertainty.items():
                if h == "mean" and field.endswith("adjusted"):
                    continue
                record[field] = a[j, k]
            records.append(
                {
                    key: value if isinstance(value, str) or np.isfinite(value) else None
                    for key, value in record.items()
                }
            )
    anchors = {}
    for k, h in enumerate(ANCHOR):
        y = d.label[:, h // 5]
        use = y >= 0
        anchors[str(h)] = {
            "n": int(use.sum()),
            "wet": int((y > 0).sum()),
            "brier": float(
                np.average((d.prob[use, k] - (y[use] > 0)) ** 2, weights=d.weight[use])
            )
            if use.any()
            else None,
        }
    metadata.update(
        issues=len(d.issue),
        first=int(d.issue[0]),
        last=int(d.issue[-1]),
        n=valid.sum(0).tolist(),
        wet=wet.sum(0).tolist(),
        anchors=anchors,
        distinct_wet_targets=len(np.unique((d.issue[:, None] + 60 * LEAD)[wet])),
        transitions={key: (valid & mask).sum(0).tolist() for key, mask in sub.items()},
    )
    return metadata, records


def rolling(d, forecasts):
    """Equal-weight visible rows at each assumed issue age, conditional on availability."""
    result = {}
    for age in (0, 5, 10, 15, 20, 25):
        targets = np.arange(age, 61, 15)
        labels = d.label[:, targets // 5]
        use = (labels >= 0) * d.weight[:, None]
        result[age] = {"minutes": targets.tolist(), "scores": {}}
        for key, p in forecasts.items():
            grid = np.empty((len(d.issue), 13))
            grid[:, ANCHOR // 5] = d.prob
            grid[:, LEAD // 5] = p
            errors = (grid[:, targets // 5] - (labels > 0)) ** 2
            by_lead = (errors * use).sum(0) / use.sum(0)
            result[age]["scores"][key] = {"mean": by_lead.mean(), "now": by_lead[0]}
    return result
