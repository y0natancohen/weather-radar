"""Fit monotone conditional station intensity on the Phase 76 wet windows."""
import gzip
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax, softmax

RESEARCH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RESEARCH / "76-station-calibration"))
from station_fit import indexed_windows, rain_target
from score import checksum
from replay_station import FUTURE

RADAR = RESEARCH / "58-future/projections.csv.gz"
RADAR_SHA = "2cdd98abebecf530ef5d2654cf1bae7317e02a383d58c4d639b6e598f0ddd2c1"
LEVELS = np.arange(4)


def signals(x):
    # Each issue has a growth, rank and persistence triplet per anchor.
    rank = x[:, [1, 4, 7, 10]]
    if not np.isfinite(rank).all() or (rank < 0).any():
        raise ValueError("Invalid square-root echo rank")
    return np.stack([rank[:, 1:], np.repeat(rank[:, :1], 3, axis=1)], axis=2)


def projections():
    if checksum(RADAR) != RADAR_SHA:
        raise ValueError("Unexpected radar archive")
    with gzip.open(RADAR) as stream:
        archive = np.loadtxt(stream, delimiter=",", skiprows=1)
    return archive


def training(archive):
    order = {int(t): i for i, t in enumerate(archive[:, 0])}
    if len(order) != len(archive):
        raise ValueError("Duplicate radar minute")
    rows = [(issue, FUTURE.index(h), weight, window)
            for issue, (h, weight, window), _ in indexed_windows()]
    issues, lead, weight, depths = map(np.asarray, zip(*rows, strict=True))
    centers = np.arange(len(rows)) * 5 + 2
    y = rain_target.labels(depths.ravel(), centers)
    rate = rain_target.rate_labels(depths.ravel(), centers)
    use = y > 0
    np.testing.assert_array_equal(use, rate > 0)
    # One complete +60 wet label lacks a Phase 58 projection. Never impute a clear echo.
    available = np.isin(issues, archive[:, 0])
    np.testing.assert_array_equal(issues[use & ~available], [28926500])
    use &= available
    idx = [order[t] for t in issues[use]]
    x = signals(np.sqrt(archive[idx, 1:]))[np.arange(len(idx)), lead[use]]
    return issues[use], lead[use], weight[use], x, {"total": y[use] - 1, "rate": rate[use] - 1}


def fit(x, h, y, weights, shares, columns):
    center = np.array([np.average(x[h == j], axis=0, weights=weights[h == j]) for j in range(3)])
    design = (x - center[h])[:, columns]
    baseline = np.log(shares[h])

    def objective(beta):
        logp = log_softmax(baseline + (design @ beta)[:, None] * LEVELS, axis=1)
        error = np.exp(logp) @ LEVELS - y
        loss = -weights @ logp[np.arange(len(y)), y]
        return loss, design.T @ (weights * error)

    result = minimize(objective, np.zeros(len(columns)), method="L-BFGS-B", jac=True,
                      bounds=[(0, None)] * len(columns))
    if not result.success:
        raise RuntimeError(result.message)
    slopes = np.zeros(2)
    slopes[list(columns)] = result.x
    return dict(center=center.tolist(), slopes=slopes.tolist())


def predict(shares, x, params):
    score = (x - np.asarray(params["center"])) @ np.asarray(params["slopes"])
    return softmax(np.log(shares) + score[..., None] * LEVELS, axis=-1)
