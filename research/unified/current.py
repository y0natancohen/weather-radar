"""Evaluate fixed Now blends and historical probability corrections on the later cohort."""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

TRANSFER = Path(__file__).resolve().parents[1] / "coast-transfer"
sys.path.insert(0, str(TRANSFER))
import now_replay as replay


def calibrate(design, y, weights, split):
    train = design[:split]

    def loss(beta):
        z = train @ beta
        residual = weights[:split] * (expit(z) - y[:split])
        value = weights[:split] @ (np.logaddexp(0, z) - y[:split] * z)
        return value + 0.5 * beta @ beta, train.T @ residual + beta

    fit = minimize(loss, np.zeros(design.shape[1]), jac=True, method="L-BFGS-B")
    if not fit.success:
        raise RuntimeError(fit.message)
    return expit(design @ fit.x)


def compare():
    replay.check_decision()
    issue, fields, y, weights, split = replay.reference()
    with gzip.open(TRANSFER / replay.ARCHIVE) as stream:
        smooth = np.loadtxt(stream, delimiter=",")[:, 1]
    center, shares = replay.predict(*fields[:, :5].T)
    np.testing.assert_allclose(center, fields[:, -1])
    x = np.column_stack([np.ones(len(y)), logit(np.clip(smooth, 1e-9, 1 - 1e-9))])
    trend = np.sqrt(fields[:, 3]) - np.sqrt(fields[:, 4])
    methods = {
        "smoothed": smooth,
        "center": center,
        "half": 0.5 * (smooth + center),
        "quarter": 0.75 * smooth + 0.25 * center,
        "logistic": calibrate(x, y, weights, split),
        "trend": calibrate(np.column_stack([x, trend]), y, weights, split),
    }
    labels = replay.cohorts()[1][3]
    wet = y[split:]
    np.testing.assert_array_equal(labels > 0, wet)
    days, index = np.unique(issue[split:] // 1440, return_inverse=True)
    draws = np.random.default_rng(20261217).integers(len(days), size=(2000, len(days)))
    models = {}
    for name, p in methods.items():
        threshold = replay.best_threshold(
            list(
                zip(
                    np.repeat(p[:split], weights[:split]).tolist(),
                    np.repeat(y[:split], weights[:split]).tolist(),
                    strict=True,
                )
            )
        )
        q = p[split:]
        decisions = replay.counts(list(zip(q.tolist(), wet.tolist(), strict=True)), threshold)
        distribution = np.column_stack([1 - q, q[:, None] * shares[split:]])
        cumulative = distribution.cumsum(axis=1)[:, :-1]
        errors = (cumulative - (labels[:, None] <= np.arange(4))) ** 2
        delta = (q - wet) ** 2 - (smooth[split:] - wet) ** 2
        boot = np.bincount(index, weights=delta)[draws].sum(axis=1) / np.bincount(index)[draws].sum(
            axis=1
        )
        metrics = dict(
            decisions,
            cutoff=threshold,
            brier=errors[:, 0].mean(),
            rps=errors.mean(),
            log_loss=-np.log(np.where(wet, q, 1 - q)).mean(),
            absolute_bias=abs(q.mean() - wet.mean()),
            paired_brier_interval=np.quantile(boot, [0.025, 0.975]).tolist(),
        )
        models[name] = metrics
        ref = models["smoothed"]
        metrics["strict_win"] = all(
            metrics[k] < ref[k] for k in ("brier", "rps", "log_loss", "absolute_bias", "fn", "fp")
        ) and all(metrics[k] > ref[k] for k in ("recall", "precision", "f1"))
    return {"train": split, "test": len(wet), "wet": int(wet.sum()), "models": models}


if __name__ == "__main__":
    print(json.dumps(compare(), allow_nan=False, indent=2))
