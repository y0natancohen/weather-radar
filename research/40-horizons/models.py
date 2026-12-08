"""Horizon-specific and pooled corrections to the deployed Tel Aviv radar forecasts."""

import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "serving"))
from calibration import HORIZONS, horizon_models

sys.path.insert(0, str(HERE.parent / "35-wet-skill"))
import run_trials as trials

PARAMETERS = horizon_models()
TRANSFER = np.array(
    json.loads((HERE.parent / "37-transitions/lock.json").read_text())["coefficients"]
)
# Phase 35 orders the template columns as intensity, occurrence for each signal and direction.
INTENSITY = slice(0, None, 2)
OCCURRENCE = slice(1, None, 2)


def templates(lead, features):
    coefficients, shares = PARAMETERS[lead]
    wet = trials.study.prior.growth_probability(features[:, 0], coefficients)
    return trials.templates(features, wet, np.asarray(shares), "occurrence")


def fit_weights(base, delta, y, weights):
    # The finite-difference solver in phase 35 stalls on some smaller temporal
    # blocks. Use the same convex objective and limits with exact derivatives.
    errors = base.cumsum(axis=1)[:, :-1] - (y[:, None] <= np.arange(4))
    changes = delta.cumsum(axis=1)[:, :-1, :]

    def coefficients(w):
        w = w / w.sum()
        linear = np.einsum("i,ij,ijk->k", w, errors, changes) / 2
        matrix = np.einsum("i,ijk,ijl->kl", w, changes, changes) / 4
        return linear, matrix

    def quadratic(w):
        linear, matrix = coefficients(w)
        scale = max(np.abs(linear).max(), np.abs(matrix).max(), 1e-12)
        return (
            lambda b: (linear @ b + b @ matrix @ b) / scale,
            lambda b: (linear + 2 * matrix @ b) / scale,
        )

    cost, grad = quadratic(weights)
    dry_weights = weights * (y == 0)
    dry_cost, dry_grad = quadratic(dry_weights)
    n = delta.shape[-1]
    constraints = [
        dict(type="ineq", fun=lambda b: 1 - b.sum(), jac=lambda b: -np.ones(n)),
        dict(type="ineq", fun=lambda b: -dry_cost(b), jac=lambda b: -dry_grad(b)),
    ]
    dry_change = np.average(-delta[:, 0], axis=0, weights=dry_weights)
    if np.any(dry_change):
        dry_change /= np.abs(dry_change).max()
        constraints.append(
            dict(type="ineq", fun=lambda b: -dry_change @ b, jac=lambda b: -dry_change)
        )
    result = minimize(
        cost,
        np.zeros(n),
        jac=grad,
        method="SLSQP",
        bounds=[(0, 1)] * n,
        constraints=constraints,
        options=dict(ftol=1e-11, maxiter=500),
    )
    if not result.success or min(c["fun"](result.x) for c in constraints) < -1e-8:
        raise ValueError(f"Ordinal RPS fit failed: {result.message}")
    return result.x


def fit(train):
    fitted = {"by_lead": {}, "temporal_members": {}}
    pooled = []
    prior = trials.study.prior
    # Separate the two correction fits across New Year. Purge days on either side
    # to avoid adjacent issue histories or the same storm entering both fits.
    early_end = prior.midnight("2024-12-30")
    late_start = prior.midnight("2025-01-03")
    for lead in HORIZONS:
        t, y, storms, w, x = train[lead]
        use = w > 0
        t, y, storms, w, x = (arr[use] for arr in (t, y, storms, w, x))
        base, delta = templates(lead, x)
        weights = {}
        weights["specialized"] = fit_weights(base, delta, y, w)
        for name, columns in (
            ("occurrence_only", OCCURRENCE),
            ("intensity_only", INTENSITY),
        ):
            b = np.zeros(delta.shape[-1])
            b[columns] = fit_weights(base, delta[:, :, columns], y, w)
            weights[name] = b
        first = t + 2 < early_end
        second = t - lead - 20 - 59 >= late_start
        if np.intersect1d(storms[first & (y > 0)], storms[second & (y > 0)]).size:
            raise ValueError("A storm crosses the temporal ensemble embargo")
        members = [
            fit_weights(base[mask], delta[mask], y[mask], w[mask])
            for mask in (first, second)
        ]
        weights["block_ensemble"] = np.mean(members, axis=0)
        fitted["by_lead"][str(lead)] = {k: v.tolist() for k, v in weights.items()}
        fitted["temporal_members"][str(lead)] = [m.tolist() for m in members]
        pooled.append((base, delta, y, w / w.sum()))
    fitted["shared"] = fit_weights(
        *(np.concatenate(parts) for parts in zip(*pooled, strict=True))
    ).tolist()
    return fitted


def predict(fitted, lead, features):
    base, delta = templates(lead, features)
    active = (features[:, :3].max(1) > 0) | (features[:, 4] > 0) | (features[:, 6] > 0)
    per_lead = fitted["by_lead"][str(lead)]
    shared = np.asarray(fitted["shared"])
    weights = dict(
        per_lead,
        shared=shared,
        transfer15=TRANSFER,
        partial_pool=(shared + per_lead["specialized"]) / 2,
    )
    predictions = {"baseline": base}
    for name, b in weights.items():
        p = base.copy()
        p[active] += delta[active] @ b
        predictions[name] = p
    return predictions
