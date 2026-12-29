"""Fit the station's conditional intensity distribution on complete wet windows."""
import csv
import gzip
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

RESEARCH = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(RESEARCH / "31-classes"), str(RESEARCH / "coast-benchmark")]
from data import AGE, MIN, OFFSETS, PERIODS, POINT, TZ
from score import LEADS, checksum
import rain_target

GAUGE = RESEARCH / "32-maximum/gauge.csv.gz"
GAUGE_SHA = "7f1a01da7061130795b603837457cec1a5acbd0577aa67f52ebb104cf3dc18b5"


def indexed_windows():
    if checksum(GAUGE) != GAUGE_SHA:
        raise ValueError("Unexpected training archive")
    windows = []
    needed = set()
    for split in ("train_old", "train"):
        start, end = [datetime.fromisoformat(t).replace(tzinfo=TZ) for t in PERIODS[split]]
        weights = json.loads((POINT / f"{split}-design.json").read_bytes())["weights"]
        scans = json.loads((POINT / f"{split}-supported.json").read_bytes())
        if len(set(scans)) != len(scans):
            raise ValueError("Duplicate training scan")
        for scan in scans:
            stamp = datetime.strptime(scan, "%Y%m%d%H%M").replace(tzinfo=TZ)
            for lead in LEADS:
                target = stamp + (AGE + lead) * MIN
                keys = [target + offset * MIN for offset in rain_target.OFFSETS]
                if stamp - 15 * MIN >= start and keys[0] >= start and keys[-1] < end:
                    # The original fit also required ten surrounding minutes. Keep
                    # that cohort available to isolate the center-minute rule.
                    full = [target + offset for offset in OFFSETS]
                    inside = full[0] >= start and full[-1] < end
                    windows.append((int((stamp + AGE * MIN).timestamp() // 60), lead, weights[scan], keys, full, inside))
                    needed.update(full)
    readings = {}
    with gzip.open(GAUGE, "rt") as stream:
        for row in csv.DictReader(stream):
            t = datetime.fromisoformat(row["target"])
            if t in needed:
                if t in readings:
                    raise ValueError("Duplicate training minute")
                readings[t] = float(row["mm"])
    for issue, lead, weight, keys, full, inside in windows:
        historical = inside and all(t in readings for t in full)
        yield issue, (lead, weight, [readings.get(t, np.nan) for t in keys]), historical


def training_windows():
    for _, row, historical in indexed_windows():
        yield row, historical


def fit(windows, *, center_only=False):
    leads, weights, depths = map(np.asarray, zip(*windows, strict=True))
    if (depths.shape != (len(leads), 5) or not np.isin(leads, LEADS).all()
            or not np.isfinite(weights).all() or (weights <= 0).any()):
        raise ValueError("Invalid station training rows")
    centers = np.arange(len(leads)) * 5 + 2
    total = rain_target.labels(depths.ravel(), centers)
    rate = rain_target.rate_labels(depths.ravel(), centers)
    if not np.array_equal(np.sign(total), np.sign(rate)):
        raise ValueError("Total and rate disagree on complete wet windows")
    eligible = rate > 0
    if center_only:
        eligible &= depths[:, 2] > 0
    fitted = {}
    for h in LEADS:
        use = eligible & (leads == h)
        if not use.any():
            raise ValueError(f"No complete wet calibration examples for +{h}")
        fitted[h] = {"n": int(use.sum()), "off_center": int((use & (depths[:, 2] == 0)).sum())}
        for name, labels in (("total", total), ("rate", rate)):
            counts = np.bincount(labels[use] - 1, weights=weights[use], minlength=4)
            # Retain the champion's half-count smoothing for rare wet classes.
            fitted[h][name] = ((counts + 0.5) / (counts.sum() + 2)).tolist()
    return fitted
