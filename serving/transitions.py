"""Wet occurrence from transported echoes for the two short regional leads."""

import json
from functools import lru_cache
from importlib import import_module
from pathlib import Path

import numpy as np
from scipy.special import expit, softmax

from research.rain_target import require_target

FIT_PATH = Path(__file__).with_suffix(".json")
# Keep feature transforms and the hidden layer identical to the research fit.
network = import_module("research.65-transitions.neural")
CHANNELS = [
    "lead15",
    "lead30",
    "lead60",
    "now_growth",
    "now_rank",
    "now_persistence",
    "latest_local_rank",
    "previous_local_rank",
    "growth",
    "rank",
    "persistence",
    "area_growth",
    "area_rank",
    "area_persistence",
    "rank_lk_point",
    "rank_lk_rank",
    "rank_lk_area",
    "rank_lk_area_rank",
    "combined_point",
    "combined_rank",
    "combined_area",
    "combined_area_rank",
    "dual_point",
    "dual_area",
]
CLASSES = ["dry", "onset", "clearance", "continuation"]


def validate(fit):
    require_target(fit)
    if (
        fit["channels"] != CHANNELS
        or fit["classes"] != CLASSES
        or fit["seeds"] != list(network.SEEDS)
        or fit["width"] != network.WIDTH
    ):
        raise ValueError("Unexpected transition model layout")
    for name, shape in (
        ("mean", (24,)),
        ("scale", (24,)),
        ("params", (3, 332)),
        ("coefficients", (3, 12)),
        ("intercepts", (3,)),
    ):
        a = np.asarray(fit[name], dtype=float)
        if a.shape != shape or not np.isfinite(a).all():
            raise ValueError(f"Invalid transition parameters for {name}")
    if np.min(fit["scale"]) <= 0:
        raise ValueError("Invalid neural scale")
    return fit


@lru_cache(maxsize=1)
def model():
    return validate(json.loads(FIT_PATH.read_bytes()))


def neural_features(x, tracks):
    return network.features(x, tracks, "nn_dual")


def feature_product(rows, coefficients):
    # BLAS selects different reductions for a point and a grid. A last-bit
    # difference can flip the inclusive alert decision at the fitted cutoff.
    # A contiguous last axis gives NumPy the same pairwise reduction on
    # ARM and x86 without architecture-specific fused dot products.
    return np.sum(rows[:, None, :] * np.ascontiguousarray(coefficients.T), axis=-1)


def neural_probability(features, *, fit=None):
    if (
        features.ndim != 2
        or features.shape[1] != len(CHANNELS)
        or not np.isfinite(features).all()
    ):
        raise ValueError("Invalid neural input")
    if fit is None:
        fit = model()
    z = network.standardize(features[:, None], fit["mean"], fit["scale"])[:, 0]
    members = []
    for member in np.asarray(fit["params"]):
        logits, _, _ = network.forward(
            member, z, len(CLASSES), multiply=feature_product
        )
        if not np.isfinite(logits).all():
            raise ValueError("Invalid neural logits")
        # Both onset and continuation represent a wet future window.
        p = softmax(logits, axis=1)
        members.append(p[:, 1] + p[:, 3])
    return np.mean(members, axis=0)


def neural(x, tracks, *, fit=None):
    a = neural_features(x, tracks)
    return neural_probability(a.reshape(-1, len(CHANNELS)), fit=fit).reshape(len(x), 3)


def conditional(features, *, fit=None):
    if features.ndim != 2 or features.shape[1] != 12 or not np.isfinite(features).all():
        raise ValueError("Invalid conditional input")
    if fit is None:
        fit = model()
    logits = (
        feature_product(features, np.asarray(fit["coefficients"]).T) + fit["intercepts"]
    )
    if not np.isfinite(logits).all():
        raise ValueError("Invalid conditional logits")
    gate, start, persist = expit(logits).T
    return (1 - gate) * start + gate * persist


def blend15(base, nn):
    return 0.25 * base + 0.75 * nn
