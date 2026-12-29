"""Verification contract for rain forecasts and champion comparisons."""
import math
from bisect import bisect_right
from decimal import Decimal
from numbers import Real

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


RATE_TARGET = "rain_peak3_in_centered5_v1"
RATE_CLASSES = ("Dry", "Light", "Moderate", "Heavy", "Violent")
RATE_THRESHOLDS = (1 / 24, 1 / 6, 5 / 6)  # mm/min
_THREE_MINUTE_DEPTHS = tuple(3 * rate for rate in RATE_THRESHOLDS)


def _rate_class(window):
    peak = max(math.fsum(window[i:i+3]) for i in range(3))
    if peak == 0:
        return 0
    level = bisect_right(_THREE_MINUTE_DEPTHS, peak)
    # Decimal gauge readings can sum to just below a cut in binary, including
    # 0.01 + 0.48 + 2.01 mm. Resolve those ties without moving the cut.
    if level < 3 and math.isclose(peak, _THREE_MINUTE_DEPTHS[level], rel_tol=1e-6):
        values = [Decimal(str(x)) for x in window]
        if max(sum(values[i:i+3]) for i in range(3)) >= Decimal(str(_THREE_MINUTE_DEPTHS[level])):
            level += 1
    return 1 + level


def rate_observed(readings, target, *, unit=1):
    """Strongest three-minute average inside five complete minute-ending depths."""
    if isinstance(unit, bool) or not isinstance(unit, Real) or not math.isfinite(unit) or unit <= 0:
        raise ValueError("Expected a positive minute interval")
    keys = [target + k * unit for k in OFFSETS]
    if any(t not in readings for t in keys):
        return None
    window = [readings[t] for t in keys]
    if any(isinstance(x, bool) or not isinstance(x, Real) or not math.isfinite(x) or x < 0 for x in window):
        raise ValueError("Invalid gauge amount")
    return _rate_class(window)


def rate_labels(mm, indices):
    """Vector labels with -1 for incomplete windows, including out-of-range centers."""
    import numpy as np

    depths = np.asarray(mm)
    centers = np.asarray(indices)
    if depths.ndim != 1 or depths.dtype.kind not in "iuf":
        raise ValueError("Expected a one-dimensional depth series")
    if centers.ndim != 1 or (centers.size and centers.dtype.kind not in "iu"):
        raise ValueError("Expected one-dimensional integer center indices")
    out = np.full(len(centers), -1, dtype=int)
    if len(depths) < 5:
        return out
    inside = np.flatnonzero((centers >= 2) & (centers < len(depths)-2))
    window = depths[centers[inside].astype(np.intp)[:, None] + OFFSETS]
    complete = (np.isfinite(window) & (window >= 0)).all(axis=1)
    out[inside[complete]] = 0
    wet = complete & (window > 0).any(axis=1)
    out[inside[wet]] = np.fromiter((_rate_class(row) for row in window[wet]), dtype=int)
    return out


def rps(y, mass, weights=None):
    """Mean of the four cumulative boundary Brier scores over aligned observations."""
    import numpy as np

    labels = np.asarray(y)
    probs = np.asarray(mass)
    if labels.size == 0 or labels.dtype.kind not in "iu" or not np.isin(labels, range(5)).all():
        raise ValueError("Expected complete class labels 0 through 4")
    if (probs.shape != labels.shape + (5,) or probs.dtype.kind not in "iuf"
            or not np.isfinite(probs).all() or (probs < 0).any() or (probs > 1).any()
            or not np.allclose(probs.sum(axis=-1), 1, rtol=0, atol=1e-7)):
        raise ValueError("Expected five normalized probabilities per observation")
    if weights is not None:
        weights = np.asarray(weights)
        if (weights.shape != labels.shape or weights.dtype.kind not in "iuf"
                or not np.isfinite(weights).all() or (weights <= 0).any()):
            raise ValueError("Expected positive finite weights matching observations")
    cumulative = probs.astype(float).cumsum(axis=-1)[..., :4]
    error = cumulative - (labels[..., None] <= np.arange(4))
    return float(np.average(np.mean(error**2, axis=-1), weights=weights))
