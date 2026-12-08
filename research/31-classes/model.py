"""Calibrate projected radar coverage to a categorical distribution at each lead."""
from bisect import bisect_right
from math import isfinite


HORIZONS = (5, 10, 15, 30, 60)
CLASSES = ("Dry", "Few drops", "Light rain", "Moderate rain", "Heavy rain")
CUTS = (0.01, 0.05, 0.20, 0.50, 0.80)


def radar_bin(row):
    signals = [float(row[k]) for k in ("growth", "live", "max5")]
    if not all(isfinite(x) and 0 <= x <= 1 for x in signals):
        raise ValueError("Radar coverage must be finite and between zero and one")
    growth, live, neighborhood = signals
    return bisect_right(CUTS, (2 * growth + live + neighborhood) / 4)


def distribution(counts, prior, strength):
    total = sum(counts) + strength
    return [(v + strength * p) / total for v, p in zip(counts, prior, strict=True)]


def fit(train_rows):
    bins = {h: [[0.] * len(CLASSES) for _ in range(len(CUTS) + 1)] for h in HORIZONS}
    for row in train_rows:
        day = str(row["scan"])[:8]
        if not ("20241110" <= day < "20250105" or "20251124" <= day < "20251222"):
            raise ValueError(f"Scan outside training calendars: {day}")
        h, y, w = row["horizon"], row["label"], float(row["weight"])
        if not isfinite(w) or w <= 0 or y not in range(len(CLASSES)):
            raise ValueError("Invalid weight or class")
        bins[h][radar_bin(row)][y] += w

    base, probabilities = {}, {}
    for horizon, groups in bins.items():
        counts = [sum(values) for values in zip(*groups, strict=True)]
        if sum(counts) <= 0:
            raise ValueError(f"No training rows at +{horizon}")
        # Half a count per class keeps log scores finite for rare training outcomes.
        prior = distribution(counts, [1 / len(CLASSES)] * len(CLASSES), 2.5)
        key = str(horizon)
        base[key] = prior
        # Shrink sparse radar strata toward the same-lead unconditional frequencies.
        probabilities[key] = [distribution(group, prior, 20.) for group in groups]
    return {"classes": list(CLASSES), "cuts": list(CUTS), "prior_strength": 20.,
            "baseline": base, "probabilities": probabilities}


def predict(model, row):
    if model["cuts"] != list(CUTS) or model["classes"] != list(CLASSES):
        raise ValueError("Model class ordering or radar bins changed")
    return list(model["probabilities"][str(row["horizon"])][radar_bin(row)])


def baseline(model, row):
    return list(model["baseline"][str(row["horizon"])])
