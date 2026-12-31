"""Phase 72 rain occurrence between the four published radar anchors."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.ndimage import gaussian_filter
from scipy.special import softmax

from research.rain_target import require_target
from serving.transitions import CLASSES, network

LEADS = (5, 10, 20, 25, 35, 40, 45, 50, 55)
LAYOUT = {
    "leads": list(LEADS),
    "classes": CLASSES,
    "seeds": list(network.SEEDS),
    "width": network.WIDTH,
    "method": "spatial_flow",
}


def validate(fit):
    require_target(fit)
    if any(fit[k] != v for k, v in LAYOUT.items()):
        raise ValueError("Unexpected motion model layout")
    weights = {}
    for key, shape in (("mean", (42,)), ("scale", (42,)), ("params", (3, 548))):
        a = np.asarray(fit[key], dtype=float)
        if a.shape != shape or not np.isfinite(a).all():
            raise ValueError(f"Invalid motion parameters for {key}")
        weights[key] = a
    if weights["scale"].min() <= 0:
        raise ValueError("Invalid motion scale")
    return weights


@lru_cache(maxsize=1)
def model():
    return validate(json.loads(Path(__file__).with_suffix(".json").read_bytes()))


def probability(features):
    if features.shape[-1] != 42 or not np.isfinite(features).all():
        raise ValueError("Invalid motion input")
    fit = model()
    cells = features.reshape(-1, 1, 42)
    z = network.standardize(cells, fit["mean"], fit["scale"])[:, 0]
    members = []
    for params in fit["params"]:
        logits = network.forward(params, z, len(CLASSES))[0]
        members.append(softmax(logits, axis=1)[:, [1, 3]].sum(axis=1))
    result = np.mean(members, axis=0)
    if not np.isfinite(result).all():
        raise ValueError("Invalid motion probability")
    return result.reshape(features.shape[:-1])


def patch_features(image):
    # Keep the Phase 63 quantization and Phase 65 float32 spread reduction.
    rank = np.pad(image[..., 1], 2, mode="reflect")
    windows = sliding_window_view(rank, (25, 25))
    peak = windows.max(axis=(-1, -2)) / 255
    spread = windows.std(axis=(-1, -2), dtype=np.float32) / 255
    return np.concatenate(
        [image[10:-10, 10:-10, 2:14] / 255, peak[..., None], spread[..., None]], axis=-1
    )


def trajectory_features(pair, index, lead):
    point = np.stack([a[index] for a in pair], axis=-1).astype(float)
    # At the coverage edge reflect the two missing pixels beyond the scan crop.
    local = gaussian_filter(
        point, (lead + 10) / 10, axes=(0, 1), radius=12, mode="mirror"
    )
    return np.sqrt(np.concatenate([point, local], axis=-1)[10:-10, 10:-10])


def predict(projected, local, areas, tracks, images, trajectories, *, leads=None):
    if leads is None:
        leads = LEADS
    if not leads or any(h not in range(5, 61, 5) for h in leads) or len(set(leads)) != len(leads):
        raise ValueError("Expected unique five-minute motion leads through +60")
    points = projected[:, :, 2:-2, 2:-2].transpose(0, 2, 3, 1)
    context = [
        np.concatenate([areas[h], track, patch_features(image)], axis=-1)
        for h, track, image in zip((15, 30, 60), tracks, images, strict=True)
    ]
    anchors = (0, 15, 30, 60)
    result = {}
    for i, lead in enumerate(leads):
        right = int(np.searchsorted(anchors, lead))
        left = right - 1
        w = (lead - anchors[left]) / (anchors[right] - anchors[left])
        point = points[left] + w * (points[right] - points[left])
        # The area and tracker banks begin at +15, including for +5 and +10.
        other = context[0]
        if left:
            other = context[left - 1] + w * (context[left] - context[left - 1])
        inputs = np.concatenate(
            [
                np.full((*point.shape[:2], 1), lead / 60),
                points[0],
                local,
                point,
                other,
                *(trajectory_features(pair, i, lead) for pair in trajectories),
            ],
            axis=-1,
        )
        result[str(lead)] = probability(inputs).tolist()
    return result
