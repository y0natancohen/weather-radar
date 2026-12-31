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
from serving import timeline_motion as motion
from serving import transitions

NEIGHBORHOOD = motion_kernel(np.zeros((1, 3, 2)))[0]


@lru_cache(maxsize=1)
def model():
    fit = json.loads((HERE / "regional.json").read_bytes())
    require_target(fit)
    if fit["dual"]["method"] != "dual":
        raise ValueError("Expected dual-flow radar model")
    return fit


def _motion_areas(fields, projected, leads):
    if fields is None:
        return {lead: np.zeros((62, 62, 3)) for lead in leads}
    # Reflect only beyond the original projection. The two-cell margin still
    # contains measured values and must participate in edge neighborhoods.
    patches = {}
    for lead in leads:
        padded = np.pad(
            projected[LEADS.index(lead) + 1],
            ((0, 0), (10, 10), (10, 10)),
            mode="reflect",
        )
        patches[lead] = sliding_window_view(padded, (25, 25), axis=(1, 2))
    velocity = np.stack([fields[k][1:, 2:-2, 2:-2] for k in ("vx", "vy")], axis=-1)
    means = {lead: np.empty((62, 62, 3)) for lead in leads}
    # Limit temporary arrays to one grid row on the embedded host.
    for y in range(62):
        kernel = motion_kernel(velocity[:, y].swapaxes(0, 1))
        for lead in leads:
            means[lead][y] = np.einsum(
                "xyz,fxyz->xf", kernel[:, LEADS.index(lead)], patches[lead][:, y]
            )
    return means


def motion_area(fields, projected):
    return _motion_areas(fields, projected, [60])[60]


def tracker_features(coverage, rank, lead, *, neural=False):
    weights = NEIGHBORHOOD[LEADS.index(lead)]
    point = np.stack([coverage, rank], axis=-1)
    padded = np.pad(point, ((2, 2), (2, 2), (0, 0)), mode="reflect")
    patches = sliding_window_view(padded, (25, 25), axis=(0, 1))
    local = np.einsum("ij,xyfij->xyf", weights, patches)
    values = np.sqrt(np.concatenate([point[10:-10, 10:-10], local], axis=-1))
    if neural:
        # Match the fitted neural coverage transformation, including the
        # float32 point square root and contiguous single-channel reduction.
        values[..., 0] = np.sqrt(coverage[10:-10, 10:-10])
        windows = np.ascontiguousarray(patches[:, :, 0])
        values[..., 2] = np.sqrt(np.einsum("xyij,ij->xy", windows, weights))
    return values


def _projections(frames, *, early):
    tr = learned.tr
    flow = tr.flows(frames, ["lk", "rank"])
    combined, strength = tr.forecast(
        frames, flow["lk"], [5, 8, 14] if early else [8], "combined"
    )
    pure, rank = tr.forecast(frames, flow["rank"], [5, 8, 14] if early else [14])
    images = learned.features(frames)
    scores, _ = learned.infer(images, model()["dual"])
    middle = tracker_features(combined[int(early)], strength[int(early)], 30)
    late = tracker_features(scores[2], rank[-1], 60, neural=True)
    if not early:
        return middle, late
    tracks = [
        np.concatenate(
            [
                tracker_features(pure[i], rank[i], h),
                middle if h == 30 else tracker_features(combined[i], strength[i], h),
            ],
            axis=-1,
        )
        for i, h in enumerate(LEADS)
    ]
    short = np.concatenate(
        [tracks[0], tracker_features(scores[0], rank[0], 15, neural=True)[..., ::2]],
        axis=-1,
    )
    hour = np.concatenate([tracks[2], late[..., ::2]], axis=-1)
    return middle, late, short, hour, tracks, images, flow


def projections(frames):
    return _projections(frames, early=False)


def _echoes(frames, fields):
    if fields is None:
        if any(mask.any() for mask, _ in frames[-2:]):
            raise ValueError("Missing projections for active scans")
        projected = np.zeros((4, 3, 66, 66))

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

    cells = np.ix_(GRID[2:-2] - 1, GRID[2:-2] - 1)
    local = np.stack(
        [
            sliding_window_view(rank, (3, 3))[cells].mean(axis=(-2, -1), dtype=float)
            for _, rank in frames[-1:-3:-1]
        ],
        axis=-1,
    )
    return projected, local


def _base_design(projected, local, area, combined, dual):
    current, early, middle, late = [features(*row[:, 2:-2, 2:-2]) for row in projected]
    base = current[..., 1:]
    local = np.sqrt(local)
    return {
        15: np.concatenate([early, base], axis=-1),
        30: np.concatenate([middle, base, local, combined], axis=-1),
        60: np.concatenate(
            [late, base, local, features(*np.moveaxis(area, -1, 0))[..., 1:], dual],
            axis=-1,
        ),
    }


def design(frames, fields):
    projected, local = _echoes(frames, fields)
    return _base_design(
        projected, local, motion_area(fields, projected), *projections(frames)
    )


def _probabilities(rows):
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


def predict(frames, fields):
    """Original Phase 64 replay used by the benchmark and delay experiments."""
    return _probabilities(design(frames, fields))


def _design(frames, fields):
    projected, local = _echoes(frames, fields)
    areas = _motion_areas(fields, projected, LEADS)
    combined, dual, short, hour, tracks, images, flow = _projections(frames, early=True)
    rows = _base_design(projected, local, areas[60], combined, dual)
    # The neural fit consumes raw echo strengths and local ranks, before
    # the square-root transform used by the five-class regional predictor.
    now, target = projected[:2, :, 2:-2, 2:-2].transpose(0, 2, 3, 1)
    lead = np.broadcast_to([1.0, 0.0, 0.0], now.shape)
    early = np.concatenate([lead, now, local, target, areas[15], short], axis=-1)
    last = projected[3, :, 2:-2, 2:-2].transpose(1, 2, 0)
    late = np.concatenate([lead[..., ::-1], now, local, last, areas[60], hour], axis=-1)
    return (rows, early, late), (projected, local, areas, tracks, images), flow


def transition_design(frames, fields):
    return _design(frames, fields)[0]


def predict_grid(frames, fields, *, leads=motion.LEADS):
    anchors, context, flow = _design(frames, fields)
    steps = [(h + 10) // 5 for h in leads]
    trajectories = [learned.tr.forecast(frames, flow[k], steps) for k in ("rank", "lk")]
    return (*_anchors(*anchors), motion.predict(*context, trajectories, leads=leads), context)


def predict_with_base(frames, fields):
    """Keep the matched Coast blend on the original Phase 64 probability."""
    return _anchors(*transition_design(frames, fields))


def _anchors(rows, early, late):
    base = _probabilities(rows)
    shape = base[15][0].shape
    p15 = transitions.neural_probability(early.reshape(-1, 24)).reshape(shape)
    p30 = transitions.conditional(rows[30][..., 1:].reshape(-1, 12)).reshape(shape)
    result = {
        15: (transitions.blend15(base[15][0], p15), base[15][1]),
        30: (p30, base[30][1]),
        60: (
            transitions.neural_probability(late.reshape(-1, 24)).reshape(shape),
            base[60][1],
        ),
    }
    return result, base
