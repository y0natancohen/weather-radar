"""Radar-only inputs from the last four scans."""

import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
REF = HERE.parent / "62-radar-tracking"
sys.path.insert(0, str(REF))
import transport as tr

STEPS = (5, 8, 14)
CHANNELS = 15


def features(frames):
    velocity = tr.flows(frames, ["rank", "lk"])
    mask, rank = frames[-1]
    result = np.zeros((3, 82, 82, CHANNELS), np.uint8)
    if not any(f[0].any() for f in frames):
        return result
    flow = velocity["rank"]
    halo = 24
    crop = np.s_[halo:-halo, halo:-halo]
    mask = mask.astype(np.float32)
    old = frames[0][0].astype(np.float32)
    rank = rank.astype(np.float32)

    def blur(a, sigma):
        return cv2.GaussianBlur(a, (0, 0), sigma)

    for i, ((step, x, y), (_, u, v)) in enumerate(
        zip(
            tr.trajectory(flow, STEPS, halo),
            tr.trajectory(velocity["lk"], STEPS, halo),
            strict=True,
        )
    ):
        p = tr.sample(mask, x, y)
        r = tr.sample(rank, x, y)
        q = tr.sample(mask, u, v)
        prev = tr.sample(
            old, x - 3 * tr.sample(flow[0], x, y), y - 3 * tr.sample(flow[1], x, y)
        )
        center = mask[123 - halo : 205 + halo, 123 - halo : 205 + halo]
        channels = [
            p,
            r / 17,
            blur(p, 2),
            blur(p, 5),
            blur(p, 10),
            blur(r, 3) / 17,
            blur(r, 10) / 17,
            blur(q, 2),
            blur(q, 6),
            blur(center, 4),
            blur(center, 10),
            blur(prev, 4),
            np.minimum(1, np.hypot(x - u, y - v) / 30),
            blur(q, 12),
            q,
        ]
        result[i] = np.rint(255 * np.stack([a[crop] for a in channels], axis=-1))
        # Preserve every integer rank threshold after quantization.
        result[i, :, :, 1] = np.floor(15 * r[crop])
    return result


SMOOTH = {"smooth2": 2, "smooth5": 3, "smooth10": 4}


def design(x, method):
    if x.ndim < 3 or x.shape[1] != 3 or x.shape[-1] != CHANNELS:
        raise ValueError("Expected batch with three horizons and all channels")
    width = {"single": 7, "dual": CHANNELS}[method]
    values = x[..., :width].astype(np.float32) / 255
    leads = np.eye(3, dtype=np.float32).reshape(1, 3, *([1] * (x.ndim - 3)), 3)
    return np.concatenate([values, np.broadcast_to(leads, (*x.shape[:-1], 3))], axis=-1)


def infer(x, config):
    method = config["method"]
    rank = x[..., 1].astype(np.float32) / 15
    if method in SMOOTH or method == "rank":
        channel = 0 if method == "rank" else SMOOTH[method]
        return x[..., channel].astype(np.float32) / 255, rank
    single = x.ndim == 4
    features = design(x[None] if single else x, method)
    a = features.reshape(-1, features.shape[-1])
    for i, (w, b) in enumerate(config["layers"]):
        if i:
            np.maximum(a, 0, out=a)
        a = a @ np.asarray(w, np.float32).T + np.asarray(b, np.float32)
    logits = a.reshape(rank.shape)
    return 1 / (1 + np.exp(-np.clip(logits, -60, 60))), rank
