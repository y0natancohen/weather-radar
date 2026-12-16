"""Five-minute rainfall around issue time from the ten-minute radar projection."""
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from scipy.special import softmax


@lru_cache(maxsize=1)
def coefficients():
    path = Path(__file__).resolve().parents[1] / "research/57-now/model.json"
    return np.asarray(json.loads(path.read_bytes()), dtype=float)


def features(growth, rank, persistence):
    return np.stack([np.ones_like(growth), np.sqrt(growth), rank, persistence], axis=-1)


def predict(growth, rank, persistence):
    logits = features(growth, rank, persistence) @ coefficients()
    if not np.isfinite(logits).all():
        raise ValueError("Invalid issue-time radar features")
    wet = 1 - softmax(logits, axis=-1)[..., 0]
    return wet, softmax(logits[..., 1:], axis=-1)
