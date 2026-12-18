"""Replay the verified secondary gauge windows using issue-time scans."""

import argparse
import csv
import gzip
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "64-regional"))
from secondary import grid, spatial
from station import station


def extract(paths):
    return station(
        grid,
        [grid.live.image_fields(path) for path in paths],
        (spatial.LAT, spatial.LON),
        0,
    )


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
    if (
        len(jobs) != previous["eligible_issues"]
        or len({t + 60 * h for t, h in labels}) != previous["unique_targets"]
    ):
        raise ValueError("Verification panel mismatch")
    x, tracks, patch = map(
        np.stack, zip(*(extract(paths) for _, paths in jobs), strict=True)
    )
    return {
        "issue": np.array([t // 60 for t, _ in jobs]),
        "x": x,
        "tracks": tracks,
        "patch": patch,
        "labels": np.array(
            [[labels.get((t, h), -1) for h in spatial.LEADS] for t, _ in jobs]
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("directory", "cache", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    np.savez(args.output, **run(args.directory, args.cache))
