"""Check spatial transfer on explicitly measured Bet Dagan windows only."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import sys
from contextlib import redirect_stdout
from datetime import UTC, datetime, timedelta
from pathlib import Path
from statistics import mean

research = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(research), str(research / "coast-benchmark")]
from rain_target import observed
from score import CONTENT_SHA256, LEADS, TARGET, Benchmark, checksum
from unified import experiment

sys.path.insert(0, str(experiment.R / "44-spatial"))
from sites import INTERVALS, STATIONS, minute

LAT, LON, NAME, SID, _ = STATIONS["bet_dagan"]


def add_reading(readings, row):
    stamp = datetime.fromisoformat(row["orig_winter_date"])
    if (
        row["sid"] != SID
        or row["sname"] != NAME + "_1m"
        or stamp.utcoffset() != timedelta(hours=2)
        or stamp.second
        or stamp.microsecond
    ):
        raise ValueError("Invalid station or time")
    t = int(stamp.timestamp()) // 60
    amount = row["Rain_1_min"]
    value = None if amount in (None, "-") else float(amount)
    if value is not None and (
        not math.isfinite(value) or value < 0 or isinstance(amount, bool)
    ):
        raise ValueError("Invalid rain amount")
    if t in readings and readings[t] != value:
        raise ValueError("Conflicting gauge records")
    readings[t] = value
    return t


def explicit(cache):
    readings = {}
    digests = {}
    for start, end in INTERVALS:
        if not start.startswith("202611"):
            continue
        path = cache / f"{SID}-Rain_1_min-{start}-{end}.json.gz"
        digests[path.name] = checksum(path)
        lo, hi = minute(start), minute(end)
        with gzip.open(path) as stream:
            for row in json.load(stream)["data"]["records"]:
                if not lo <= add_reading(readings, row) <= hi:
                    raise ValueError("Gauge record outside requested dates")
    return {t: v for t, v in readings.items() if v is not None}, digests


def targets(keys, readings):
    return {
        (t, h): y for t, h in keys if (y := observed(readings, t // 60 + h)) is not None
    }


def distance_km():
    lat, lon = STATIONS["coast"][:2]
    a = math.sin(math.radians(LAT - lat) / 2) ** 2
    b = (
        math.cos(math.radians(lat))
        * math.cos(math.radians(LAT))
        * math.sin(math.radians(LON - lon) / 2) ** 2
    )
    return 12742 * math.asin(math.sqrt(a + b))


def weights(km):
    return {
        "regional": 0,
        "coast": 1,
        "coast_25": 0.25,
        "coast_50": 0.5,
        "distance": math.exp(-km / 10),
    }


def metrics(rows):
    loss = []
    groups = {False: [], True: []}
    for y, wet, shares in rows:
        errors = experiment.errors([1 - wet, *(wet * s for s in shares)], y)
        loss.append(mean(errors))
        groups[y > 0].append(errors[0])
    return {
        "brier": mean(groups[True] + groups[False]),
        "rps": mean(loss),
        "wet_brier": mean(groups[True]) if groups[True] else None,
        "dry_brier": mean(groups[False]) if groups[False] else None,
    }


def regional(directory, issues, controls):
    # Phase 31 imports panels from 07-point. Phase 49 also supplies a panels module.
    sys.path.insert(0, str(experiment.R / "07-point"))
    with redirect_stdout(sys.stderr):
        import grid

    bench = Benchmark(directory)
    with gzip.open(bench.verified("eval.csv.gz"), "rt") as stream:
        paths = {
            experiment.stamp(row["issue_utc"]): row["snapshot"]
            for row in csv.DictReader(stream)
        }

    def cell(site):
        left, top = grid.live.pixel(*site)
        x, y = left-grid.live.CENTER[0]+33, top-grid.live.CENTER[1]+33
        if not (2 <= x < 64 and 2 <= y < 64):
            raise ValueError("Station outside forecast grid")
        return x, y

    predictions = {}
    for t in sorted(issues):
        with gzip.open(bench.verified(paths[t])) as stream:
            packet = json.load(stream)
        if experiment.stamp(packet["issue_utc"]) != t or len(packet["radar"]) != 4:
            raise ValueError("Invalid issue or radar history")
        frames = [grid.live.image_fields(bench.verified(p)) for p in packet["radar"]]
        # The archived controls and blends refer to the pre-Phase 64 calibration.
        fields = grid.live.features(frames, (5, 8, 14))["combined"]
        x, y = cell((LAT, LON))
        cx, cy = cell(grid.live.COAST)
        for h, field in zip(LEADS, fields, strict=True):
            key = t, h
            coeff, shares = experiment.horizon_models()[h]
            wet = grid.live.compare.study.prior.growth_probability(field.astype(float), coeff)
            if not math.isclose(
                wet[cy][cx], controls[key]["grid"], rel_tol=0, abs_tol=1e-6
            ):
                raise ValueError("Coast projection mismatch")
            predictions[key] = float(wet[y][x]), shares
    return predictions


def evaluate(directory, cache):
    source, _ = experiment.benchmark_rows(directory)
    controls = {(r.issue, r.lead): r.probabilities for r in source}
    readings, digests = explicit(cache)
    labels = targets(controls, readings)
    issues = {t for t, _ in labels}
    local = regional(directory, issues, controls)
    scores = {}
    for name, weight in weights(distance_km()).items():
        by_lead = {}
        for h in LEADS:
            rows = []
            for key, label in labels.items():
                if key[1] == h:
                    p, shares = local[key]
                    wet = (1 - weight) * p + weight * controls[key]["coast"]
                    rows.append((label, wet, shares))
            by_lead[str(h)] = metrics(rows)
        scores[name] = {
            **by_lead,
            "mean": {k: mean(r[k] for r in by_lead.values()) for k in ("brier", "rps")},
        }
    return {
        "target_id": TARGET,
        "benchmark_sha256": CONTENT_SHA256,
        "cache_sha256": digests,
        "site": NAME,
        "distance_km": distance_km(),
        "coast_weights": weights(distance_km()),
        "eligible_issues": len(issues),
        "issue_dates_utc": sorted(
            {datetime.fromtimestamp(t, UTC).date().isoformat() for t in issues}
        ),
        "unique_targets": len({t + h * 60 for t, h in labels}),
        "class_counts": {
            str(h): [
                sum(v == c and j == h for (_, j), v in labels.items()) for c in range(5)
            ]
            for h in LEADS
        },
        "excluded": len(controls) - len(labels),
        "scores": scores,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("cache", type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.directory, args.cache), indent=2, allow_nan=False))
