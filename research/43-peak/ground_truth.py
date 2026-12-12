"""Ten-minute peak one-minute accumulation around a forecast target."""
import numpy as np

OFFSETS = np.arange(-4, 6)


def peak_mm(mm, indices):
    positions = np.asarray(indices)[:, None] + OFFSETS
    values = np.asarray(mm, dtype=float)
    if not values.size:
        return np.full(len(positions), np.nan)
    window = values[positions.clip(0, len(values)-1)]
    valid = ((positions >= 0) & (positions < len(values)) & np.isfinite(window) & (window >= 0)).all(axis=1)
    return np.where(valid, window.max(axis=1), np.nan)


def labels(mm, indices):
    peak = peak_mm(mm, indices)
    return np.where(np.isfinite(peak), np.digitize(peak, [.1, .2, .3, .7]), -1)
