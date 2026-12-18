"""Issue-time local area and echo-position models using frozen Phase 63 inputs."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PREV = HERE.parent / "63-learned-radar"
sys.path.insert(0, str(PREV))
import learned

ARMS = (PREV / "arms.json").read_bytes()
NETWORK = json.loads(ARMS)["dual"]
DUAL_SHA256 = hashlib.sha256(ARMS).hexdigest()
METHODS = (
    "retuned",
    "growth",
    "blend",
    "adaptive",
    "area",
    "rank_detail",
    "dual_detail",
    "mixture",
)


def candidates(x, area_model):
    if (
        x.ndim != 5
        or x.shape[1] != 3
        or x.shape[-1] != learned.CHANNELS
        or x.dtype != np.uint8
    ):
        raise ValueError("Expected three uint8 radar maps with 15 channels per issue")
    dual, _ = learned.infer(x, NETWORK)
    area, _ = learned.infer(x, area_model)
    rank = x[..., 0].astype(np.float32) / 255
    smooth = x[..., 3].astype(np.float32) / 255
    earlier = x[..., 11].astype(np.float32) / 255
    # Anchor narrow echoes to advection, while trusting the network more for broad fronts.
    weight = 0.5 * np.clip(1 - 2 * x[..., 4].astype(np.float32) / 255, 0, 1)
    growth = np.clip(dual + 0.35 * (smooth - earlier), 0, 1)
    return {
        "retuned": dual,
        "growth": growth,
        "blend": 0.75 * dual + 0.25 * rank,
        "adaptive": (1 - weight) * dual + weight * rank,
        "area": area,
        "rank_detail": np.clip(area + 0.35 * (rank - smooth), 0, 1),
        "dual_detail": np.clip(area + 0.5 * (dual - smooth), 0, 1),
        "mixture": (1 - weight) * (0.5 * dual + 0.5 * area) + weight * rank,
    }


def predict(x, fit=None):
    if fit is None:
        fit = json.loads((HERE / "fit.json").read_bytes())
        if fit["dual_sha256"] != DUAL_SHA256:
            raise ValueError("Parent network changed")
    picks = fit["methods"]
    cuts = np.asarray(fit["cuts"], np.float32)
    if len(picks) != 3 or cuts.shape != (3,) or not ((cuts > 0) & (cuts < 1)).all():
        raise ValueError("Invalid horizon selection")
    outputs = candidates(x, fit["area"])
    return np.stack([outputs[name][:, j] for j, name in enumerate(picks)], axis=1), cuts
