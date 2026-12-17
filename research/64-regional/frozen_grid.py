"""Compare the regional fallback on the exact Coast v2 evaluation snapshots."""

import argparse
import csv
import gzip
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "serving")]
import grid
from calibration import horizon_models

sys.path.insert(0, str(HERE.parent / "coast-benchmark"))
from score import CONTENT_SHA256, LEADS, TARGET, Scorer, brier, checksum


def forecast(job):
    issue, paths = job
    slot = datetime.fromisoformat(issue)
    frames = [grid.live.image_fields(path) for path in paths]
    snapshot = grid.build_grid(slot, frames)
    meta = snapshot["grid"]
    x, y = grid.live.pixel(*grid.live.COAST)
    x, y = x - meta["x0"], y - meta["y0"]
    combined = grid.live.features(frames, (5, 8, 14))["combined"]
    controls = horizon_models()
    for_row = {}
    for j, h in enumerate(LEADS):
        p = grid.live.compare.study.prior.growth_probability(
            float(combined[j, y + 2, x + 2]), controls[h][0]
        )
        candidate = snapshot["leads"][1 + j]
        if candidate["minutes"] != h:
            raise ValueError("Horizon mismatch")
        for_row[issue, h] = (float(p), candidate["wet_probability"][y][x])
    return for_row


def paired_forecasts(scorer, workers):
    bench = scorer.benchmark
    with gzip.open(bench.verified("eval.csv.gz"), "rt") as stream:
        paths = {}
        for row in csv.DictReader(stream):
            k = row["issue_utc"]
            if paths.setdefault(k, row["snapshot"]) != row["snapshot"]:
                raise ValueError("Inconsistent snapshot")
    jobs = []
    for k, path in paths.items():
        with gzip.open(bench.verified(path)) as stream:
            packet = json.load(stream)
        if packet["issue_utc"] != k or len(packet["radar"]) != 4:
            raise ValueError("Invalid radar snapshot")
        jobs.append((k, [bench.verified(p) for p in packet["radar"]]))
    pairs = {}
    with ProcessPoolExecutor(workers) as pool:
        for values in pool.map(forecast, jobs, chunksize=4):
            pairs.update(values)
    return pairs


def run(directory, workers):
    scorer = Scorer(directory)
    pairs = paired_forecasts(scorer, workers)
    issues = len({key[0] for key in pairs})
    report = {
        "target_id": TARGET,
        "benchmark": CONTENT_SHA256,
        "fit": checksum(ROOT / "serving/regional.json"),
        "issues": issues,
    }
    for i, model in enumerate(("grid", "candidate")):
        predictions = {k: v[i] for k, v in pairs.items()}
        report[model] = {
            "brier": brier(scorer.truth, predictions),
            "leads": {
                str(h): sum(
                    (p - scorer.truth[k]) ** 2
                    for k, p in predictions.items()
                    if k[1] == h
                )
                / issues
                for h in LEADS
            },
        }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    print(json.dumps(run(args.directory, args.workers), indent=2, allow_nan=False))
