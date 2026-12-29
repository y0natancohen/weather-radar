"""Coast conditional intensity from the existing regional radar projections."""
import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.special import softmax

from research.rain_target import RATE_TARGET


def summarize(patch):
    if patch.shape[1:] != (25, 25, 15) or patch.dtype != np.uint8:
        raise ValueError("Invalid radar patch")
    parts = [patch[:, 12, 12, 2:14] / 255]
    for r in (2, 5, 12):
        ranks = patch[:, 12-r:13+r, 12-r:13+r, 1].astype(float) / 15
        parts.extend([ranks.max((1, 2)), ranks.mean((1, 2)), ranks.std((1, 2)),
                      (ranks >= 6).mean((1, 2))])
    return np.column_stack(parts)


@lru_cache(maxsize=1)
def model():
    raw = Path(__file__).with_suffix(".json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != "b94a7c746ec8db8fb4ddac5075191259e5ba7bbe53e9d551a7298f39015068cc":
        raise ValueError("Unexpected spatial weights")
    fit = json.loads(raw)
    if fit.pop("target") != RATE_TARGET:
        raise ValueError("Wrong intensity target")
    return {k: np.array(v) for k, v in fit.items()}


def predict(context, x, y):
    projected, local, areas, tracks, images = context
    point = np.sqrt(projected[:, :, y+2, x+2])
    recent = np.sqrt(local[y, x])
    area = np.sqrt([areas[h][y, x] for h in (15, 30, 60)])
    motion = np.stack([track[y, x] for track in tracks])
    # Projected images extend ten cells beyond the published grid.
    patch = summarize(images[:, y-2:y+23, x-2:x+23])
    shared = np.tile(np.r_[point[0], recent, recent[0] - recent[1]], (3, 1))
    features = np.column_stack([np.eye(3), point[1:], shared, area, motion, patch])
    if not np.isfinite(features).all():
        raise ValueError("Invalid station features")
    fit = model()
    z = (features[:, fit["columns"]] - fit["mean"]) / fit["scale"]
    logits = z.clip(-6, 6) @ fit["coef"].T + fit["intercept"]
    return (softmax(logits, axis=1) @ fit["mapping"]).tolist()
