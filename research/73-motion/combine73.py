"""Cross-fit the combination rules on development storms, then freeze for replay."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "72-five-minute"))
from models72 import FRACTION, LEAD, LEFT, RIGHT, check_probability, mix
from rain73 import ARMS, STEPS

RULES = ("direct", "half", "weight", "offset", "joint", "gate")


def folds(d):
    groups = np.unique(d.group)
    shuffled = np.random.default_rng(73).permutation(groups)
    for part in np.array_split(shuffled, 5):
        hold = np.isin(d.group, part)
        if not hold.any():
            raise ValueError("Missing held-out calibration groups")
        # Keep four input scans and the last possible target disjoint across folds.
        bounds = d.issue[:, None] + np.array([-87, 87]) * 60
        lo = np.searchsorted(d.issue[hold], bounds[:, 0], side="left")
        hi = np.searchsorted(d.issue[hold], bounds[:, 1], side="right")
        fit = lo == hi
        if np.any(hold & fit) or not fit.any():
            raise ValueError("Invalid calibration split")
        yield fit, hold


def balanced(valid, weight):
    w = valid * weight[:, None]
    sums = w.sum(0)
    if (sums <= 0).any():
        raise ValueError("Every lead needs calibration support")
    return (w / sums) * (len(valid) / len(LEAD))


def fixed_weight(left, right, y, w):
    diff = right - left
    denom = np.sum(w * diff**2)
    if denom <= 0:
        raise ValueError("Cannot identify a mixing weight for identical predictions")
    return float(np.clip(np.sum(w * diff * (y - left)) / denom, 0, 1))


def objective(beta, x, y, w, start, slope, gate):
    score = x @ beta
    if gate:
        ratio = expit(score)
        err = start + slope * ratio - y
        loss = w @ (err**2)
        gradient = x.T @ (2 * w * err * slope * ratio * (1 - ratio))
    else:
        eta = start + score
        loss = w @ (np.logaddexp(0, eta) - y * eta)
        gradient = x.T @ (w * (expit(eta) - y))
    # Shrink corrections toward linear and the gate toward even weights.
    return loss + beta @ beta, gradient + 2 * beta


def odds(a):
    return logit(np.clip(a, 1e-5, 1 - 1e-5))


@dataclass
class Inputs:
    linear: np.ndarray
    network: np.ndarray
    evidence: np.ndarray

    def design(self, rule):
        if rule == "offset":
            return self.evidence
        delta = self.network - self.linear
        return np.concatenate(
            [
                self.evidence,
                delta[..., None],
                np.abs(delta)[..., None],
                ((odds(self.network) - odds(self.linear)) / 4)[..., None],
            ],
            axis=2,
        )


def terms(p, network, fields, keys):
    left, right = p[:, LEFT], p[:, RIGHT]
    linear = mix(p, FRACTION)
    slope = right - left
    base = np.stack(
        [
            np.ones_like(linear),
            np.broadcast_to(LEAD / 60, linear.shape),
            np.broadcast_to(FRACTION - 0.5, linear.shape),
            linear,
            slope,
            np.abs(slope),
            linear * (1 - linear),
        ],
        axis=2,
    )
    inputs = [base]
    for key in keys:
        field = np.sqrt(fields[key])
        real = field[:, STEPS]
        interpolated = mix(field[:, [0, 3, 6, 12]], FRACTION)
        inputs.extend([real, real - interpolated])
    return Inputs(linear, network, np.concatenate(inputs, axis=2))


def calibrate(x, y, weights, mask, rule):
    linear, network = x.linear[mask], x.network[mask]
    w = balanced(y[mask] >= 0, weights[mask])
    rain = (y[mask] > 0).astype(float)
    if rule == "weight":
        return fixed_weight(linear, network, rain, w)
    design = x.design(rule)[mask]
    gate = rule == "gate"
    start = linear if gate else odds(linear)
    result = minimize(
        objective,
        np.zeros(design.shape[2]),
        jac=True,
        method="L-BFGS-B",
        args=(
            design.reshape(-1, design.shape[2]),
            rain.ravel(),
            w.ravel(),
            start.ravel(),
            (network - linear).ravel(),
            gate,
        ),
        options={"ftol": 1e-10, "maxiter": 500},
    )
    if not result.success:
        raise ValueError(f"Invalid {rule} calibration: {result.message}")
    return result.x.tolist()


def predict(x, mask, rule, parameter):
    linear, network = x.linear[mask], x.network[mask]
    if rule == "direct":
        return network
    if rule == "half":
        return 0.5 * (network + linear)
    if rule == "weight":
        return linear + parameter * (network - linear)
    if rule not in ("gate", "offset", "joint"):
        raise ValueError("Unknown probability rule")
    scores = x.design(rule)[mask] @ np.asarray(parameter)
    if rule == "gate":
        return linear + expit(scores) * (network - linear)
    return expit(odds(linear) + scores)


def combinations(d, network, fields, name, station=None):
    valid = d.split == 1
    if (
        not valid.any()
        or not (d.split[~valid] == 2).all()
        or (np.diff(d.split) < 0).any()
    ):
        raise ValueError("Expected calibration then test")
    cal = d.subset(valid)
    n = len(cal.issue)
    x = terms(d.prob, network, fields, ARMS[name])
    xc = Inputs(x.linear[:n], x.network[:n], x.evidence[:n])
    if station is not None:
        ix, prob = station
        coast = terms(
            prob,
            network[ix],
            {k: v[ix] for k, v in fields.items() if k in ARMS[name]},
            ARMS[name],
        )
    forecasts, transfer, params = {}, {}, {}
    for rule in RULES:
        key = name + "." + rule
        a = np.full_like(network, np.nan)
        coefficient = None
        if rule in ("direct", "half"):
            a[valid] = predict(x, valid, rule, None)
        else:
            for fit, hold in folds(cal):
                fit_params = calibrate(xc, cal.y, cal.weight, fit, rule)
                a[np.flatnonzero(hold)] = predict(xc, hold, rule, fit_params)
            coefficient = calibrate(xc, cal.y, cal.weight, np.ones(n, bool), rule)
            params[key] = coefficient
        a[~valid] = predict(x, ~valid, rule, coefficient)
        check_probability(a, d.y.shape)
        forecasts[key] = a
        if station is not None:
            transfer[key] = predict(coast, slice(None), rule, coefficient)
            check_probability(transfer[key], (len(ix), len(LEAD)))
    return forecasts, transfer, params
