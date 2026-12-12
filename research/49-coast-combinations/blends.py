"""Champion-anchored Coast mixtures. Each fit sees only its supplied active cases."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

ROLES = {
    "radar": ["radar"],
    "network": [
        "radar_local",
        "radar_neighbors",
        "radar_network",
        "radar_network_mixed",
        "radar_network_mixed_local_hidden",
    ],
    "strict": ["strict_radar", "strict_all_full", "strict_all_masked"],
    "location": ["coast_relative_radar", "kfar_relative_radar"],
    "donor": ["only_named_donor", "no_gauges"],
    "all_inputs": [
        "all_full",
        "all_masked",
        "all_full_local_hidden",
        "all_masked_local_hidden",
    ],
    "distillation": ["hard_matched", "distilled_matched", "hard_all_2025_eligible"],
    "auxiliary": [
        "gauge_only_matched",
        "gauge_and_future_radar",
        "gauge_only_unrestricted",
    ],
}
METHODS = [
    "champion",
    "equal_roles",
    "best_single",
    "convex",
    "convex_by_lead",
    "recalibrate",
    "signed_roles",
]
LEADS = (15, 30, 60)


def group_predictions(experts):
    keys = [key for members in ROLES.values() for key in members]
    if sorted(keys) != sorted(experts):
        raise ValueError(
            "The experiment roles must account for every expert exactly once"
        )
    return {
        role: np.mean([experts[key] for key in keys], axis=0)
        for role, keys in ROLES.items()
    }


def case_weights(lead):
    levels, ids, counts = np.unique(lead, return_inverse=True, return_counts=True)
    return 1 / (len(levels) * counts[ids])


def score(y, p, lead):
    return float(case_weights(lead) @ ((y - p) ** 2))


def role_matrix(panel):
    return np.column_stack(list(group_predictions(panel["expert"]).values()))


def standard_design(p, h, d, signed):
    columns = [
        (h == 30).astype(float),
        (h == 60).astype(float),
        logit(np.clip(p, 1e-5, 1 - 1e-5)),
    ]
    if signed:
        columns.extend(d.T)
    return np.column_stack(columns)


def simplex(d, y_minus_p, h):
    w = case_weights(h)

    def objective(b):
        err = d @ b - y_minus_p
        return w @ (err**2) + 0.002 * (b @ b), 2 * (d.T @ (w * err) + 0.002 * b)

    res = minimize(
        objective,
        np.zeros(d.shape[1]),
        method="SLSQP",
        jac=True,
        bounds=[(0, 0.5)] * d.shape[1],
        constraints=[
            {
                "type": "ineq",
                "fun": lambda b: 0.5 - b.sum(),
                "jac": lambda b: -np.ones_like(b),
            }
        ],
        options={"ftol": 1e-12, "maxiter": 500},
    )
    if not res.success:
        raise RuntimeError(res.message)
    return res.x.tolist()


def fit(method, panel, mask):
    p = panel["champion"][mask]
    h, y = panel["rows"][mask, 2:4].T
    if not len(y) or set(h) != set(LEADS):
        raise ValueError("Each training fold needs all leads")
    d = role_matrix(panel)[mask] - p[:, None]
    spec = {"method": method}
    if method in ("champion", "equal_roles"):
        return spec
    if method == "best_single":
        candidates = panel["expert"] | {
            "group_" + k: v for k, v in group_predictions(panel["expert"]).items()
        }
        best = score(y, p, h)
        spec.update(key=next(iter(candidates)), weight=0.0)
        for key, q in candidates.items():
            for a in (0.1, 0.25, 0.5):
                loss = score(y, p + a * (q[mask] - p), h)
                if loss < best:
                    best = loss
                    spec.update(key=key, weight=a)
    elif method == "convex":
        spec["weights"] = simplex(d, y - p, h)
    elif method == "convex_by_lead":
        spec["weights"] = {
            str(k): simplex(d[h == k], (y - p)[h == k], h[h == k]) for k in LEADS
        }
    elif method in ("recalibrate", "signed_roles"):
        x = standard_design(p, h, d, method == "signed_roles")
        mean = x.mean(axis=0)
        sd = x.std(axis=0)
        sd[sd < 1e-6] = 1.0
        z = np.column_stack([np.ones(len(h)), (x - mean) / sd])
        w = case_weights(h)
        offset = logit(np.clip(p, 1e-5, 1 - 1e-5))

        def objective(b):
            eta = offset + z @ b
            return (
                w @ (np.logaddexp(0, eta) - y * eta) + 0.05 * (b @ b),
                z.T @ (w * (expit(eta) - y)) + 0.1 * b,
            )

        res = minimize(
            objective,
            np.zeros(z.shape[1]),
            jac=True,
            method="L-BFGS-B",
            options={"ftol": 1e-13},
        )
        if not res.success:
            raise RuntimeError(res.message)
        spec.update(mean=mean.tolist(), sd=sd.tolist(), coefficients=res.x.tolist())
    else:
        raise ValueError(method)
    return spec


def predict(spec, panel):
    method = spec["method"]
    raw = panel["champion"]
    out = raw.copy()
    m = panel["active"]
    p = raw[m]
    h = panel["rows"][m, 2]
    d = role_matrix(panel)[m] - p[:, None]
    if method == "champion":
        return out
    if method == "equal_roles":
        out[m] = p + 0.25 * d.mean(axis=1)
    elif method == "best_single":
        candidates = panel["expert"] | {
            "group_" + k: v for k, v in group_predictions(panel["expert"]).items()
        }
        out[m] = p + spec["weight"] * (candidates[spec["key"]][m] - p)
    elif method == "convex":
        out[m] = p + d @ spec["weights"]
    elif method == "convex_by_lead":
        for k in LEADS:
            out[m & (panel["rows"][:, 2] == k)] = (
                p[h == k] + d[h == k] @ spec["weights"][str(k)]
            )
    elif method in ("recalibrate", "signed_roles"):
        x = standard_design(p, h, d, method == "signed_roles")
        z = np.column_stack([np.ones(len(h)), (x - spec["mean"]) / spec["sd"]])
        out[m] = expit(
            logit(np.clip(p, 1e-5, 1 - 1e-5)) + np.clip(z @ spec["coefficients"], -1, 1)
        )
    else:
        raise ValueError(method)
    if not np.all(np.isfinite(out) & (out >= 0) & (out <= 1)):
        raise ValueError(f"Invalid probabilities from {method}")
    return out
