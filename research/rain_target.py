"""Verification contract for rain forecasts and champion comparisons."""
import math

TARGET = "rain_sum_m2_p2_v1"
OFFSETS = (-2, -1, 0, 1, 2)


def total(readings, target, *, unit=1):
    values = [readings[target + k * unit] for k in OFFSETS]
    if any(isinstance(v, bool) or not math.isfinite(v) or v < 0 for v in values):
        raise ValueError("Invalid gauge amount")
    return math.fsum(values)


def observed(readings, target, *, unit=1):
    if any(target + k * unit not in readings for k in OFFSETS):
        return None
    ticks = round(total(readings, target, unit=unit) * 10)
    return min(ticks, 3) if ticks < 7 else 4


def labels(mm, indices):
    import numpy as np

    positions = indices[:, None] + np.asarray(OFFSETS)
    valid = (positions >= 0) & (positions < len(mm))
    window = np.where(valid, mm[positions.clip(0, len(mm)-1)], np.nan)
    complete = (np.isfinite(window) & (window >= 0)).all(axis=1)
    ticks = np.rint(window.sum(axis=1)*10)
    return np.where(complete, np.digitize(ticks, [1, 2, 3, 7]), -1)


def require_target(record):
    if record.get("target_id") != TARGET:
        raise ValueError("Evaluation requires complete centered five-minute rain totals")
