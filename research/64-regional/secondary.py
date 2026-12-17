"""Secondary spatial check at Bet Dagan on verified five-minute windows."""

import argparse
import csv
import gzip
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
# Spawned workers inherit Phase 49 paths. Grid needs Phase 07 panels.
sys.path[:0] = [str(ROOT / "serving"), str(HERE.parent / "07-point")]
import grid
from calibration import horizon_models

sys.path.insert(0, str(HERE.parent))
from unified import spatial


def forecast(job):
    issue, paths = job
    frames = [grid.live.image_fields(path) for path in paths]
    packet = grid.build_grid(datetime.fromtimestamp(issue, UTC), frames)
    meta = packet["grid"]
    px, py = grid.live.pixel(spatial.LAT, spatial.LON)
    x, y = px - meta["x0"], py - meta["y0"]
    if not (0 <= x < meta["width"] and 0 <= y < meta["height"]):
        raise ValueError("Station outside grid")
    growth = grid.live.features(frames, (2, 5, 8, 14))["combined"][
        1:, 2:-2, 2:-2
    ].astype(float)
    controls = horizon_models()
    result = {}
    for i, h in enumerate(spatial.LEADS):
        row = packet["leads"][i + 1]
        if row["minutes"] != h or row["target_time"] != issue + 60 * h:
            raise ValueError("Invalid verification time")
        coeff, shares = controls[h]
        # Repeat the historical projection at its original precision.
        wet = grid.live.compare.study.prior.growth_probability(growth[i], coeff)
        result[issue, h] = {
            "grid": (float(wet[y, x]), shares),
            "candidate": (row["wet_probability"][y][x], row["wet_shares"][y][x]),
        }
    return result


def run(directory, cache):
    previous = json.loads((HERE.parent / "unified/spatial.json").read_bytes())
    readings, digests = spatial.explicit(cache)
    if (
        previous["cache_sha256"] != digests
        or previous["benchmark_sha256"] != spatial.CONTENT_SHA256
        or previous["target_id"] != spatial.TARGET
    ):
        raise ValueError("Spatial comparison inputs differ")
    benchmark = spatial.Benchmark(directory)
    with gzip.open(benchmark.verified("eval.csv.gz"), "rt") as stream:
        paths = {}
        for row in csv.DictReader(stream):
            issue = spatial.experiment.stamp(row["issue_utc"])
            if paths.setdefault(issue, row["snapshot"]) != row["snapshot"]:
                raise ValueError("Conflicting snapshot")
    labels = spatial.targets(((t, h) for t in paths for h in spatial.LEADS), readings)
    jobs = []
    for t in sorted({t for t, _ in labels}):
        with gzip.open(benchmark.verified(paths[t])) as stream:
            packet = json.load(stream)
        if (
            spatial.experiment.stamp(packet["issue_utc"]) != t
            or len(packet["radar"]) != 4
        ):
            raise ValueError("Invalid packet")
        jobs.append((t, [benchmark.verified(path) for path in packet["radar"]]))
    predictions = {}
    with ProcessPoolExecutor(4) as pool:
        for block in pool.map(forecast, jobs):
            predictions.update(block)
    report = {
        "target_id": spatial.TARGET,
        "benchmark_sha256": spatial.CONTENT_SHA256,
        "cache_sha256": digests,
        "model_sha256": spatial.checksum(ROOT / "serving/regional.json"),
        "site": spatial.NAME,
        "eligible_issues": len(jobs),
        "unique_targets": len({t + 60 * h for t, h in labels}),
        "excluded": len(paths) * len(spatial.LEADS) - len(labels),
        "class_counts": {
            str(h): [
                sum(y == c and j == h for (_, j), y in labels.items()) for c in range(5)
            ]
            for h in spatial.LEADS
        },
        "scores": {},
    }
    for k in ("eligible_issues", "unique_targets", "excluded", "class_counts", "site"):
        if report[k] != previous[k]:
            raise ValueError(f"Historical spatial panel mismatch for {k}")
    for name in ("grid", "candidate"):
        metrics = {
            str(lead): spatial.metrics(
                [
                    (y, *predictions[t, h][name])
                    for (t, h), y in labels.items()
                    if h == lead
                ]
            )
            for lead in spatial.LEADS
        }
        metrics["mean"] = {
            k: mean(v[k] for v in metrics.values()) for k in ("brier", "rps")
        }
        report["scores"][name] = metrics
    for h, values in previous["scores"]["regional"].items():
        for key, old in values.items():
            actual = report["scores"]["grid"][h][key]
            if old != actual and (
                old is None
                or actual is None
                or not math.isclose(old, actual, rel_tol=0, abs_tol=1e-6)
            ):
                raise ValueError(f"Historical mismatch for {h} {key}: {old}, {actual}")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("cache", type=Path)
    args = parser.parse_args()
    report = run(args.directory, args.cache)
    (HERE / "secondary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(report["scores"])
