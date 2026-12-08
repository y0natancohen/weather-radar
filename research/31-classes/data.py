"""Build exact-minute intensity proxies for the fixed ten-minute radar-age replay."""
import csv
import gzip
import json
import math
import sys
from collections import Counter
from datetime import UTC, datetime
from functools import cache
from pathlib import Path

POINT = Path(__file__).resolve().parents[1] / "07-point"
sys.path.append(str(POINT))
from observations import load_minutes
from panels import HORIZONS, MIN, PERIODS, TZ

AGE = 10
OFFSETS = tuple(i * MIN for i in range(-7, 8))


@cache
def gauge():
    return load_minutes(extra_dir=POINT / "cache/gauge")


def classify(window):
    """Return the working label and low-end sensitivity set for 15 complete minutes."""
    if len(window) != 15:
        raise ValueError("Expected a centered fifteen-minute window")
    ticks = [round(x * 10) for x in window]
    if any(t < 0 or not math.isclose(x * 10, t, abs_tol=1e-8) for x, t in zip(window, ticks)):
        raise ValueError("Unsupported gauge precision or invalid amount")
    if ticks[7] == 0:
        return 0, [0, 1]
    center = sum(ticks[5:10])
    if center == 1:
        return (1 if sum(ticks) == 1 else 2), [1, 2]
    if center == 2:
        return 2, [2]
    if center <= 6:
        return 3, [3]
    return 4, [4]


def load(split):
    start, end = (datetime.fromisoformat(day).replace(tzinfo=TZ).astimezone(UTC)
                  for day in PERIODS[split])
    selected = json.loads((POINT / f"{split}-design.json").read_text())["weights"]
    supported = set(json.loads((POINT / f"{split}-supported.json").read_text()))
    if not supported.issubset(selected):
        raise ValueError(f"Unexpected supported origins in {split}")
    obs = gauge()
    seen = set()
    excluded = Counter()
    rows = []
    with gzip.open(POINT / f"{split}-features.csv.gz", "rt") as f:
        for r in csv.DictReader(f):
            h = int(r["scan_lead"]) - AGE
            if h not in HORIZONS:
                continue
            scan = r["scan"]
            key = scan, h
            if scan not in supported or key in seen:
                raise ValueError(f"Invalid radar origin {key} in {split}")
            seen.add(key)
            when = datetime.strptime(scan, "%Y%m%d%H%M").replace(tzinfo=TZ).astimezone(UTC)
            issue = when + AGE * MIN
            target = issue + h * MIN
            if when - 15 * MIN < start or target + OFFSETS[0] < start or target + OFFSETS[-1] >= end:
                excluded["crosses_boundary"] += 1
                continue
            window = [obs.get(target + offset) for offset in OFFSETS]
            if None in window:
                excluded["missing_gauge"] += 1
                continue
            label, allowed = classify(window)
            features = {k: float(r[k]) for k in ("growth", "live", "max5")}
            if not all(math.isfinite(x) for x in features.values()):
                raise ValueError(f"Invalid radar features for {key}")
            rows.append(dict(scan=scan, issue=issue.astimezone(TZ).isoformat(),
                             target=target.astimezone(TZ).isoformat(), horizon=h,
                             weight=selected[scan], label=label, allowed=allowed, **features))
    if len(seen) != len(supported) * len(HORIZONS):
        raise ValueError(f"Incomplete forecast features for {split}")
    return rows, dict(selected_scans=len(selected), radar_supported_scans=len(supported),
                      supported_forecasts=len(seen), evaluated_forecasts=len(rows),
                      excluded_boundary=excluded["crosses_boundary"],
                      excluded_missing_gauge=excluded["missing_gauge"])
