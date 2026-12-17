"""Causal radar-only flow (pixels per five minutes) and trajectory forecasts."""

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research.models import dense_lucaskanade, velocity

NAMES = ("still", "shift", "lk", "rank", "farneback", "smooth", "guard")
Y, X = np.indices((328, 328), dtype=np.float32)
GRID = np.arange(123, 205, dtype=np.float32)
GX, GY = np.meshgrid(GRID, GRID)


def sample(a, x, y):
    return cv2.remap(a, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def estimate_flow(images):
    if not any(image.any() for image in images):
        return np.zeros((2, *images[-1].shape), np.float32)
    vectors = dense_lucaskanade(np.stack(images).astype(np.float32))
    return np.clip(vectors, -10, 10).astype(np.float32)


def flows(frames, names=None):
    names = set(NAMES if names is None else names)
    if names.difference(NAMES) or len(frames) != 4:
        raise ValueError("Unknown flow or incomplete quartet")
    masks, ranks = zip(*frames)
    if any(a.shape != (328, 328) for a in (*masks, *ranks)):
        raise ValueError("Wrong input shape")
    out = {}
    if "still" in names:
        out["still"] = np.zeros((2, 328, 328), np.float32)
    if names & {"shift", "guard"}:
        shift = np.array(velocity(*masks[-2:]), np.float32)[:, None, None]
        out["shift"] = np.broadcast_to(shift, (2, 328, 328))
    if names & {"lk", "smooth", "guard"}:
        lk = out["lk"] = estimate_flow(masks[-3:])
    if "rank" in names:
        out["rank"] = estimate_flow([r / 16 for r in ranks[-3:]])
    if "farneback" in names:
        v = cv2.calcOpticalFlowFarneback(
            masks[-2] * 255, masks[-1] * 255, None, 0.5, 3, 21, 3, 5, 1.2, 0
        )
        out["farneback"] = np.ascontiguousarray(np.clip(v.transpose(2, 0, 1), -10, 10))
    if "smooth" in names:
        old = estimate_flow(masks[:3])
        out["smooth"] = 0.5 * (
            lk + np.stack([sample(v, X - lk[0], Y - lk[1]) for v in old])
        )
    if "guard" in names:
        reverse = estimate_flow(masks[-1:-4:-1])
        err = lk + np.stack([sample(v, X + lk[0], Y + lk[1]) for v in reverse])
        out["guard"] = np.where(np.hypot(*err) > 2, shift, lk)
    return {name: out[name] for name in NAMES if name in names}


def trajectory(flow, steps, halo=0):
    if (
        not steps
        or min(steps) < 1
        or max(steps) > 17
        or sorted(set(steps)) != list(steps)
    ):
        raise ValueError("Expected sorted unique 5-minute steps, 1 through 17")
    if halo:
        grid = np.arange(123 - halo, 205 + halo, dtype=np.float32)
        x, y = np.meshgrid(grid, grid)
    else:
        x, y = GX, GY
    for i in range(1, max(steps) + 1):
        x, y = x - sample(flow[0], x, y), y - sample(flow[1], x, y)
        if i in steps:
            yield i, x, y


def forecast(frames, flow, steps, variant="pure", *, support=None):
    if variant not in (
        "pure",
        "combined",
        "trend",
        "spread",
        "blur",
        "adaptive",
        "residual",
    ):
        raise ValueError(variant)
    if variant == "spread":
        pairs = []
        for scale, angle in ((1, 0), (0.85, 0), (1.15, 0), (1, -10), (1, 10)):
            c, s = np.cos(np.deg2rad(angle)) * scale, np.sin(np.deg2rad(angle)) * scale
            v = np.array([[c, -s], [s, c]], np.float32) @ flow.reshape(2, -1)
            pairs.append(
                forecast(frames, v.reshape(flow.shape), steps, support=support)
            )
        return tuple(np.mean(a, axis=0) for a in zip(*pairs))
    masks, ranks = zip(*frames)
    mask = masks[-1].astype(np.float32)
    halo = 20 if variant in ("combined", "residual", "blur", "adaptive") else 0
    if variant in ("combined", "residual"):
        # Use only the preceding three scans for the prior forecast. Phase 05
        # assumes a zero exterior for that residual even in the edge sensitivity.
        vx, vy = estimate_flow(masks[:-1])
        prior = cv2.remap(
            masks[-2].astype(np.float32),
            X - vx,
            Y - vy,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
        )
        error = cv2.GaussianBlur(mask - prior, (0, 0), 3.0)
    coverage, rank = [], []
    for step, x, y in trajectory(flow, steps, halo):
        crop = np.s_[halo:-halo, halo:-halo] if halo else np.s_[:, :]
        if support is not None:
            a, b = x[crop], y[crop]
            support.append(int(((a < 0) | (b < 0) | (a > 327) | (b > 327)).sum()))
        p, r = sample(mask, x, y), sample(ranks[-1], x, y)
        if variant in ("combined", "residual"):
            width = 2 if variant == "combined" and step <= 2 else 4
            p = cv2.GaussianBlur(p, (0, 0), width)
            if step >= 3 or variant == "residual":
                p = np.clip(
                    p + 0.5 * sample(error, x, y) * 2 ** (-(step - 1) / 3), 0, 1
                )
        elif variant == "trend":
            u, v = (sample(a, x, y) for a in flow)
            change = r - sample(ranks[-2], x - u, y - v)
            r = np.clip(r + 0.5 * change * 2 ** (-(step - 1) / 3), 0, 16)
            p = np.minimum(p, r)
        elif variant == "adaptive":
            p = cv2.GaussianBlur(p, (0, 0), min(9.0, step * 0.65))
        elif variant == "blur":
            d2 = np.mean((x[crop] - GX) ** 2 + (y[crop] - GY) ** 2)
            sigma = float(np.sqrt(d2 * (0.15**2 + 2 - 2 * np.cos(np.deg2rad(10))) / 5))
            if sigma > 0.05:
                p, r = [cv2.GaussianBlur(a, (0, 0), sigma) for a in (p, r)]
        coverage.append(p[crop])
        rank.append(r[crop])
    return np.clip(np.stack(coverage), 0, 1), np.clip(np.stack(rank), 0, 16)
