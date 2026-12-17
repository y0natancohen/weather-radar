"""Horizon-specific regional probabilities from the four issue-time radar scans."""

import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.special import softmax

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent / "research"
sys.path[:0] = [
    str(HERE),
    str(RESEARCH / "coast-transfer"),
    str(RESEARCH / "63-learned-radar"),
]
import learned
from coast_spatial import LEADS, motion_kernel
from nowcast import features

from research.models import GRID
from research.rain_target import require_target

NEIGHBORHOOD = motion_kernel(np.zeros((1, 3, 2)))[0]


@lru_cache(maxsize=1)
def model():
    fit = json.loads((HERE / "regional.json").read_bytes())
    require_target(fit)
    if fit["dual"]["method"] != "dual":
        raise ValueError("Expected dual-flow radar model")
    return fit


def motion_area(fields, projected):
    # Reflect only beyond the original projection. The two-cell margin still
    # contains measured values and must participate in edge neighborhoods.
    padded = np.pad(projected[3], ((0, 0), (10, 10), (10, 10)), mode="reflect")
    patches = sliding_window_view(padded, (25, 25), axis=(1, 2))
    velocity = np.stack([fields[k][1:, 2:-2, 2:-2] for k in ("vx", "vy")], axis=-1)
    means = np.empty((62, 62, 3))
    # Limit temporary arrays to one grid row on the embedded host.
    for y in range(62):
        kernel = motion_kernel(velocity[:, y].swapaxes(0, 1))[:, 2]
        means[y] = np.einsum("xyz,fxyz->xf", kernel, patches[:, y])
    return means


def tracker_features(coverage, rank, lead):
    weights = NEIGHBORHOOD[LEADS.index(lead)]
    point = np.stack([coverage, rank], axis=-1)
    padded = np.pad(point, ((2, 2), (2, 2), (0, 0)), mode="reflect")
    patches = sliding_window_view(padded, (25, 25), axis=(0, 1))
    local = np.einsum("ij,xyfij->xyf", weights, patches)
    values = np.sqrt(np.concatenate([point[10:-10, 10:-10], local], axis=-1))
    if lead == 60:
        # Match the fitted neural coverage transformation, including the
        # float32 point square root and contiguous single-channel reduction.
        values[..., 0] = np.sqrt(coverage[10:-10, 10:-10])
        windows = np.ascontiguousarray(patches[:, :, 0])
        values[..., 2] = np.sqrt(np.einsum("xyij,ij->xy", windows, weights))
    return values


def projections(frames):
    tr = learned.tr
    flow = tr.flows(frames, ["lk", "rank"])
    coverage, rank = tr.forecast(frames, flow["lk"], [8], "combined")
    combined = tracker_features(coverage[0], rank[0], 30)
    # The rain fit uses continuous neural scores and unquantized rank LK.
    _, rank = tr.forecast(frames, flow["rank"], [14])
    scores, _ = learned.infer(learned.features(frames), model()["dual"])
    dual = tracker_features(scores[2], rank[0], 60)
    return combined, dual


def design(frames, fields):
    if fields is None:
        if any(mask.any() for mask, _ in frames[-2:]):
            raise ValueError("Missing projections for active scans")
        projected = np.zeros((4, 3, 66, 66))
        area = np.zeros((62, 62, 3))
    else:
        projected = np.stack(
            [fields[k] for k in ("combined", "rank", "persistence")], axis=1
        ).astype(float)
        if (
            projected.shape != (4, 3, 66, 66)
            or not np.isfinite(projected).all()
            or projected.min() < 0
        ):
            raise ValueError("Invalid regional radar fields")
        area = motion_area(fields, projected)
    current, early, middle, late = [features(*row[:, 2:-2, 2:-2]) for row in projected]
    cells = np.ix_(GRID[2:-2] - 1, GRID[2:-2] - 1)
    local = np.sqrt(
        np.stack(
            [
                sliding_window_view(rank, (3, 3))[cells].mean(
                    axis=(-2, -1), dtype=float
                )
                for _, rank in frames[-1:-3:-1]
            ],
            axis=-1,
        )
    )
    combined, dual = projections(frames)
    base = current[..., 1:]
    return {
        15: np.concatenate([early, base], axis=-1),
        30: np.concatenate([middle, base, local, combined], axis=-1),
        60: np.concatenate(
            [late, base, local, features(*np.moveaxis(area, -1, 0))[..., 1:], dual],
            axis=-1,
        ),
    }


def predict(frames, fields):
    rows = design(frames, fields)
    result = {}
    for h in LEADS:
        beta = np.asarray(model()["coefficients"][str(h)], dtype=float)
        if beta.shape != (rows[h].shape[-1], 5):
            raise ValueError("Invalid regional coefficients")
        logits = rows[h] @ beta
        if not np.isfinite(logits).all():
            raise ValueError("Non-finite regional forecast")
        result[h] = (
            1 - softmax(logits, axis=-1)[..., 0],
            softmax(logits[..., 1:], axis=-1),
        )
    return result
