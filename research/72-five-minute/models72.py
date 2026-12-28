"""Forecast the nine missing leads without altering the four issued anchors."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict, model_validator
from scipy.interpolate import PchipInterpolator
from scipy.special import expit, logit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "coast-benchmark"), str(HERE.parent)]
from decisions import best_threshold
from rain_target import TARGET

ANCHOR = np.array([0, 15, 30, 60])
LEAD = np.setdiff1d(np.arange(0, 61, 5), ANCHOR)
RIGHT = np.searchsorted(ANCHOR, LEAD)
LEFT = RIGHT - 1
FRACTION = (LEAD - ANCHOR[LEFT]) / (ANCHOR[RIGHT] - ANCHOR[LEFT])


def check_probability(a, shape):
    if a.shape != shape or not ((a >= 0) & (a <= 1)).all():
        raise ValueError(f"Expected probabilities of shape {shape}")


class Panel(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    issue: np.ndarray
    label: np.ndarray
    prob: np.ndarray
    mass: np.ndarray
    split: np.ndarray
    weight: np.ndarray
    receipt: np.ndarray
    group: np.ndarray
    x: np.ndarray | None = None

    @model_validator(mode="after")
    def validate_arrays(self):
        n = len(self.issue)
        for a in (self.issue, self.weight, self.group, self.receipt, self.split):
            if a.shape != (n,) or not np.isfinite(a).all():
                raise ValueError("Invalid issue metadata")
        if not n or np.any(np.diff(self.issue) <= 0) or np.any(self.issue % 300):
            raise ValueError("Unsorted, duplicate or misaligned issue")
        if self.receipt.dtype != bool or not np.isin(self.split, [0, 1, 2]).all():
            raise ValueError("Invalid split or receipt flags")
        if (
            (np.diff(self.split.astype(int)) < 0).any()
            or (self.weight <= 0).any()
            or (self.weight % 1).any()
        ):
            raise ValueError(
                "Expected chronological splits and positive integer weights"
            )
        if self.label.shape != (n, 13) or not np.isin(self.label, range(-1, 5)).all():
            raise ValueError("Invalid centered class")
        if self.x is not None and (
            self.x.shape != (n, 59) or not np.isfinite(self.x).all()
        ):
            raise ValueError("Unexpected radar design")
        check_probability(self.prob, (n, 4))
        check_probability(self.mass, (n, 4, 5))
        np.testing.assert_allclose(self.mass.sum(2), 1, rtol=0, atol=1e-8)
        np.testing.assert_allclose(1 - self.mass[:, :, 0], self.prob, atol=1e-8, rtol=0)
        return self

    def subset(self, mask):
        return Panel(**{k: v[mask] for k, v in self if v is not None})

    @property
    def y(self):
        return self.label[:, LEAD // 5]

    @classmethod
    def load(cls, path):
        with np.load(path) as d:
            if "target_id" in d and str(d["target_id"]) != TARGET:
                raise ValueError("Wrong target")
            return cls(**{k: d[k] for k in cls.model_fields if k in d})


def mix(a, weight):
    fraction = weight[:, None] if a.ndim == 3 else weight
    return a[:, LEFT] * (1 - fraction) + a[:, RIGHT] * fraction


def interpolation(p):
    ease = (1 - np.cos(np.pi * FRACTION)) / 2
    return {
        "linear": mix(p, FRACTION),
        "nearest": mix(p, (FRACTION > 0.5).astype(float)),
        "previous": p[:, LEFT],
        "cosine": mix(p, ease),
        "log_odds": expit(mix(logit(p.clip(1e-6, 1 - 1e-6)), FRACTION)),
        "cubic": PchipInterpolator(ANCHOR, p, axis=1)(LEAD).clip(0, 1),
    }


def convex_weight(d, a, b, default):
    weight = d.weight[:, None] * (d.y >= 0)
    diff = b - a
    numerator = (weight * diff * ((d.y > 0) - a)).sum(0)
    denominator = (weight * diff**2).sum(0)
    return np.divide(
        numerator, denominator, out=default.copy(), where=denominator > 0
    ).clip(0, 1)


def logistic(x, y, w, use, predict, classes=2):
    fit = LogisticRegression(C=0.5, max_iter=2000, tol=1e-9)
    fit.fit(x[use], y[use].astype(int), sample_weight=w[use])
    if fit.n_iter_.max() >= fit.max_iter or not np.array_equal(
        fit.classes_, np.arange(classes)
    ):
        raise ValueError("Missing classes or unconverged regression")
    return fit.predict_proba(predict)


def anchor_models(cal, d):
    weights = convex_weight(cal, cal.prob[:, LEFT], cal.prob[:, RIGHT], FRACTION)
    p = interpolation(d.prob)
    p["fit_weight"] = mix(d.prob, weights)
    transform = lambda a: logit(a.clip(1e-5, 1 - 1e-5))
    p["four_anchor"] = np.column_stack(
        [
            logistic(transform(cal.prob), y > 0, cal.weight, y >= 0, transform(d.prob))[
                :, 1
            ]
            for y in cal.y.T
        ]
    )
    return p, weights


def motion_models(d, path):
    with np.load(path) as bank:
        stamps = bank["issue"] * 60
        index = np.searchsorted(stamps, d.issue)
        np.testing.assert_array_equal(stamps[index], d.issue)
        motion = np.sqrt(bank["motion"][index])
    np.testing.assert_allclose(
        motion[:, [3, 6, 12], 0],
        d.x[:, 23:].reshape(len(index), 3, 3, 4)[:, :, 0],
        atol=1e-6,
        rtol=0,
    )
    now = np.sqrt(d.x[:, [0, 1, 2, 12, 13]])
    wet, masses = [], []
    for h, y in zip(LEAD, d.y.T, strict=True):
        x = np.column_stack((now, motion[:, h // 5].reshape(len(y), -1)))
        use = (d.split == 0) & (y >= 0)
        test = d.split != 0
        wet.append(logistic(x, y > 0, d.weight, use, x[test])[:, 1])
        masses.append(logistic(x, y, d.weight, use, x[test], 5))
    mass = np.stack(masses, axis=1)
    return {"motion": np.column_stack(wet), "motion_classes": 1 - mass[:, :, 0]}, mass


def radar_models(d):
    n = len(d.issue)
    tracks = d.x[:, 23:].reshape(n, 3, 3, 4)[:, :, :2].reshape(n, -1)
    x = np.column_stack((np.sqrt(d.x[:, :23]), tracks))
    train = d.split == 0
    x_eval = x[~train]
    now = d.label[:, 0]
    gate = logistic(x, now > 0, d.weight, train & (now >= 0), x_eval)[:, 1]
    p = {k: [] for k in ("direct", "conditional", "boost")}
    masses = []
    for y in d.y.T:
        use = train & (y >= 0)

        def fit(mask, y=y, use=use):
            return logistic(x, y > 0, d.weight, use & mask, x_eval)[:, 1]

        p["direct"].append(fit(use))
        p["conditional"].append((1 - gate) * fit(now == 0) + gate * fit(now > 0))
        masses.append(logistic(x, y, d.weight, use, x_eval, 5))
        tree = HistGradientBoostingClassifier(
            learning_rate=0.06,
            max_iter=80,
            max_leaf_nodes=7,
            min_samples_leaf=35,
            l2_regularization=3,
            early_stopping=False,
            random_state=72,
        )
        tree.fit(x[use], y[use] > 0, sample_weight=d.weight[use])
        p["boost"].append(tree.predict_proba(x_eval)[:, 1])
    mass = np.stack(masses, axis=1)
    return {
        **{k: np.column_stack(v) for k, v in p.items()},
        "multiclass": 1 - mass[:, :, 0],
    }, mass


def choose(cal, candidates):
    weights = cal.weight[:, None] * (cal.y >= 0)
    risk = np.stack(
        [
            (((cal.y > 0) - p) ** 2 * weights).sum(0) / weights.sum(0)
            for p in candidates.values()
        ]
    )
    names = np.array(list(candidates))
    return names[risk.argmin(0)].tolist(), str(names[risk.mean(1).argmin()])


def cutoff(d, p):
    result = []
    for y, pred in zip(d.y.T, p.T, strict=True):
        valid = y >= 0
        w = d.weight[valid].astype(int)
        pairs = zip(
            np.repeat(pred[valid], w).tolist(),
            np.repeat(y[valid] > 0, w).tolist(),
            strict=True,
        )
        result.append(float(best_threshold(list(pairs))))
    return result


def strategies(data, cal, spatial=None):
    evaluate = data.split != 0
    d = data.subset(evaluate)
    forecasts, weights = anchor_models(cal, d)
    masses = {
        "linear": mix(d.mass, FRACTION),
        "fit_weight": mix(d.mass, weights),
        "nearest": mix(d.mass, (FRACTION > 0.5).astype(float)),
    }
    config = {"endpoint_weights": weights.tolist()}
    valid = d.split == 1
    if spatial is not None:
        dedicated, masses["multiclass"] = radar_models(data)
        motion, masses["motion_classes"] = motion_models(
            data, spatial.with_name("trajectories.npz")
        )
        dedicated.update(motion)
        with np.load(spatial) as bank:
            np.testing.assert_array_equal(bank["issue"], data.issue)
            for name in ("spatial_context", "spatial_flow"):
                dedicated[name] = bank[name][evaluate]
        np.testing.assert_array_equal(d.issue[valid], cal.issue)
        selected, single = choose(cal, {k: v[valid] for k, v in dedicated.items()})
        forecasts.update(dedicated)
        forecasts["selected"] = np.column_stack(
            [dedicated[k][:, j] for j, k in enumerate(selected)]
        )
        forecasts["single"] = dedicated[single]
        blend = convex_weight(
            cal,
            forecasts["linear"][valid],
            forecasts["selected"][valid],
            np.zeros(len(LEAD)),
        )
        forecasts["blend"] = (
            forecasts["linear"] * (1 - blend) + forecasts["selected"] * blend
        )
        linear = forecasts["linear"]
        single_p = forecasts["single"]
        ratio = convex_weight(cal, linear[valid], single_p[valid], np.zeros(len(LEAD)))
        slopes = single_p[valid] - linear[valid]
        weights = cal.weight[:, None] * (cal.y >= 0)
        contribution = (slopes**2 * weights).sum(0) / weights.sum(0)
        cross = (slopes * ((cal.y > 0) - linear[valid]) * weights).sum(0) / weights.sum(
            0
        )
        shared = np.clip(cross.sum() / contribution.sum(), 0, 1)
        forecasts["half"] = (linear + single_p) / 2
        forecasts["global_mix"] = linear * (1 - shared) + single_p * shared
        forecasts["lead_mix"] = linear * (1 - ratio) + single_p * ratio
        config.update(
            exploratory_global=float(shared), exploratory_per_lead=ratio.tolist()
        )
        wet_share = masses["linear"][:, :, 1:]
        totals = wet_share.sum(axis=2, keepdims=True)
        if (totals <= 0).any():
            raise ValueError("Undefined interpolated intensity")
        for key in ("blend", "half", "global_mix", "lead_mix", "single"):
            rain = forecasts[key][:, :, None]
            masses[key] = np.concatenate([1 - rain, rain * wet_share / totals], axis=2)
        config.update(selected=selected, single=single, blend_weights=blend.tolist())
    for p in forecasts.values():
        check_probability(p, d.y.shape)
    for k, a in masses.items():
        check_probability(a, (*d.y.shape, 5))
        np.testing.assert_allclose(a[:, :, 0], 1 - forecasts[k], atol=1e-8)
    return d, forecasts, masses, config
