"""Speed perturbations and a causal, advected correction to recent forecast errors."""

import cv2
import numpy as np

from research.models import GRID, LEADS, dense_lucaskanade

PARAMETERS = {
    "lk": (1.0, 0.0),
    "lk_slow": (0.85, 0.0),
    "lk_fast": (1.15, 0.0),
    "lk_res25": (1.0, 0.25),
    "lk_res50": (1.0, 0.50),
}


def _schedule(value):
    values = tuple(float(v) for v in value.split(","))
    if len(values) == 1:
        return values * len(LEADS)
    if len(values) != len(LEADS):
        raise ValueError(f"Expected one value or {len(LEADS)} values in {value!r}")
    return values


def _flow(masks):
    if not any(np.any(mask) for mask in masks):
        return np.zeros((2, *masks[-1].shape), dtype=np.float32)
    flow = dense_lucaskanade(np.stack(masks).astype(np.float32))
    return np.clip(flow, -10, 10).astype(np.float32)


def _sample(field, x, y):
    return cv2.remap(field, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)


def _recent_error(masks):
    # Estimate the previous transition as it could have been forecast one scan ago.
    vx, vy = _flow(masks[-4:-1])
    y, x = np.indices(masks[-1].shape, dtype=np.float32)
    projected = _sample(masks[-2].astype(np.float32), x - vx, y - vy)
    return cv2.GaussianBlur(masks[-1] - projected, (0, 0), 3.0)


def fields(past, configs, leads=LEADS):
    """Yield config, lead in scans, probability score, and binary prediction."""
    groups = {}
    for config in configs:
        family, sigma, threshold = config.split(":")
        speed, gain = PARAMETERS[family]
        groups.setdefault(speed, []).append((config, gain, _schedule(sigma), _schedule(threshold)))

    needs_error = any(gain for group in groups.values() for _, gain, _, _ in group)
    needed = 4 if needs_error else 3
    if len(past) < needed:
        raise ValueError(f"Expected at least {needed} historical scans")
    leads = set(leads)
    if not leads or not leads.issubset(LEADS):
        raise ValueError(f"Expected a nonempty subset of {LEADS}")
    masks = [mask for mask, _ in past]
    curr = masks[-1].astype(np.float32)
    flow = _flow(masks[-3:])
    error = _recent_error(masks) if needs_error else None
    grid = np.arange(GRID[0] - 8, GRID[-1] + 9, dtype=np.float32)
    for speed, group in groups.items():
        x, y = np.meshgrid(grid, grid)
        for lead in range(1, max(leads) + 1):
            vx, vy = (_sample(component, x, y) for component in flow)
            x -= speed * vx
            y -= speed * vy
            if lead not in leads:
                continue
            index = LEADS.index(lead)
            linear = _sample(curr, x, y)
            blurred = {}
            correction = None
            if any(gain for _, gain, _, _ in group):
                # Give recent growth/decay a fifteen-minute half-life after the first lead.
                correction = _sample(error, x, y) * 2 ** (-(lead - 1) / 3)
            for config, gain, sigmas, thresholds in group:
                sigma = sigmas[index]
                if sigma not in blurred:
                    blurred[sigma] = cv2.GaussianBlur(linear, (0, 0), sigma)
                score = blurred[sigma]
                if gain:
                    score = np.clip(score + gain * correction, 0, 1)
                score = score[8:-8, 8:-8]
                yield config, lead, score, score >= thresholds[index]
