"""Pair registered benchmark weather packets with the radar replay for all station masks."""

import argparse
import csv
import gzip
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import radar_gps as radar
import weather_gps as weather


def snapshot_index(bench):
    issues = {}
    seen = set()
    for split in ("train", "eval"):
        with gzip.open(bench.verified(f"{split}.csv.gz"), "rt") as stream:
            for row in csv.DictReader(stream):
                issue = radar.epoch(row["issue_utc"])
                key = (issue, int(row["lead_min"]))
                if key in seen or key[1] not in radar.LEADS:
                    raise ValueError(f"Duplicate or invalid benchmark key {key}")
                seen.add(key)
                if issues.setdefault(issue, row["snapshot"]) != row["snapshot"]:
                    raise ValueError("Conflicting benchmark snapshots")
    if not issues or len(seen) != len(issues) * len(radar.LEADS):
        raise ValueError("Incomplete forecast panel")
    return dict(sorted(issues.items()))


def verified_motion(cache, issues):
    if (
        not np.array_equal(cache["benchmark"], radar.CONTENT_SHA256)
        or not np.array_equal(cache["issue"], list(issues))
        or not np.array_equal(cache["pixels"], radar.PIXELS)
        or not np.array_equal(cache["names"], radar.NAMES)
    ):
        raise ValueError("Mismatched radar replay, inputs or schema")
    motion, features = cache["motion"], cache["X"]
    prefix = (len(issues), len(radar.PIXELS), 4)
    if (
        motion.shape != (*prefix, 2)
        or features.shape != (*prefix, len(radar.NAMES))
        or not np.isfinite(motion).all()
        or not np.array_equal(
            motion, features[..., [radar.NAMES.index(k) for k in ("vx", "vy")]]
        )
    ):
        raise ValueError("Mismatched radar motion")
    return motion


def run(directory, folder):
    bench = radar.benchmark(directory)
    issues = snapshot_index(bench)
    with np.load(folder / "radar.npz", allow_pickle=False) as cache:
        motion = verified_motion(cache, issues)
    shape = (*motion.shape[:-1], len(weather.NAMES))
    values = {
        name: np.empty(shape) for name in ("normal", "all", *weather.SITES, "delay")
    }
    for i, (issue, name) in enumerate(issues.items()):
        with gzip.open(bench.verified(name)) as stream:
            packet = json.load(stream)
        radar.check_times(packet, issue)
        for key, output in values.items():
            output[i] = weather.extract(
                packet,
                radar.PIXELS,
                motion[i],
                exclude=None if key in ("normal", "delay") else key,
                delay=25 if key == "delay" else 0,
            )
    with NamedTemporaryFile(dir=folder, prefix="weather-", delete=False) as tmp:
        path = Path(tmp.name)
        try:
            np.savez(
                tmp,
                issue=list(issues),
                pixels=radar.PIXELS,
                benchmark=radar.CONTENT_SHA256,
                names=weather.NAMES,
                **values,
            )
            tmp.flush()
            path.replace(folder / "weather.npz")
        finally:
            path.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    run(args.directory, args.folder)
