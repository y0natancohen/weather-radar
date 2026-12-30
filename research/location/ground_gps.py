"""Align explicit station minute readings to the v2-centered training and evaluation calendars."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import sys
from contextlib import redirect_stdout
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / ".radar-week/gps"
sys.path[:0] = [
    str(ROOT / "serving"),
    str(ROOT / "research/coast-benchmark"),
    str(ROOT / "research/44-spatial"),
    str(ROOT / "research"),
]
from geometry import radar_cell
from rain_target import OFFSETS, observed
from score import CONTENT_SHA256, LEADS, TARGET, Benchmark, checksum, read_values
from sites import INTERVALS, STATIONS, WINTER, minute

SID = STATIONS["bet_dagan"][3]

POINTS = {
    "coast": STATIONS["coast"][:2],
    "dagan": STATIONS["bet_dagan"][:2],
    "kfar": (32.13, 34.8324),
}
HORIZONS = (0, *LEADS)
MONTHS = (
    "202410",
    "202411",
    "202412",
    "202501",
    "202502",
    "202503",
    "202508",
    "202509",
    "202510",
    "202511",
    "202512",
)


def utc_minute(value):
    stamp = datetime.fromisoformat(value)
    if stamp.tzinfo is None or stamp.second or stamp.microsecond:
        raise ValueError(f"Invalid minute timestamp {value}")
    return int(stamp.timestamp()) // 60


def coast_minutes(path, digest):
    from sensor_archive import rain_amount

    if checksum(path) != digest:
        raise ValueError("Coast gauge differs from benchmark relabel source")
    readings = {}
    with gzip.open(path, "rt") as stream:
        for row in csv.DictReader(stream):
            t = utc_minute(row["target"])
            amount = rain_amount(row["mm"])
            if t in readings and readings[t] != amount:
                raise ValueError(f"Conflicting Coast readings at {t}")
            readings[t] = amount
    return readings


def station_packets(cache, extra):
    for start, end in INTERVALS:
        yield cache / f"{SID}-Rain_1_min-{start}-{end}.json.gz", start, end
    for month in MONTHS:
        year, m = int(month[:4]), int(month[4:])
        end = f"{year + (m == 12)}{m % 12 + 1:02d}010000"
        yield extra / f"truth-{SID}-{month}.json", month + "010000", end


def winter_clock(row):
    # IMS documents winter wall time even when its API writes +03:00.
    stamp = datetime.fromisoformat(row["orig_winter_date"])
    if stamp.utcoffset() not in (timedelta(hours=2), timedelta(hours=3)):
        raise ValueError(f"Invalid IMS local timestamp {stamp}")
    return {**row, "orig_winter_date": stamp.replace(tzinfo=WINTER).isoformat()}


def dagan_minutes(packets):
    from unified.spatial import add_reading

    readings = {}
    sources = {}
    for path, start, end in packets:
        lo, hi = minute(start), minute(end)
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt") as stream:
            records = json.load(stream)["data"]["records"]
        if not isinstance(records, list):
            raise TypeError(f"Invalid IMS packet {path.name}")
        for row in records:
            if not lo <= add_reading(readings, winter_clock(row)) <= hi:
                raise ValueError(f"Gauge record outside {path.name}")
        sources[path.name] = checksum(path)
    return {t: v for t, v in readings.items() if v is not None}, sources


def calendar(benchmark, split):
    raw = read_values(benchmark.verified(f"{split}.csv.gz"), "rain")
    truth = {(utc_minute(issue), h): value for (issue, h), value in raw.items()}
    times = sorted({t for t, _ in truth})
    if not times or len(raw) != len(truth) or len(truth) != len(times) * len(LEADS):
        raise ValueError(f"Invalid {split} issue calendar")
    return times, np.asarray([[truth[t, h] for h in LEADS] for t in times])


def aligned(times, readings, episodes):
    labels = np.full((len(times), len(HORIZONS)), -1, dtype=np.int8)
    storm = np.full(labels.shape, -1, dtype=np.int64)
    for i, issue in enumerate(times):
        for j, h in enumerate(HORIZONS):
            t = issue + h
            y = observed(readings, t)
            if y is None:
                continue
            labels[i, j] = y
            if y:
                (event,) = {episodes[t + k] for k in OFFSETS if t + k in episodes}
                storm[i, j] = 60 * event
            else:
                storm[i, j] = 0
    return labels, storm


def verify_coast(labels, expected):
    future = labels[:, 1:]
    if np.any(future < 0) or not np.array_equal(future > 0, expected):
        raise ValueError(
            "Coast completeness or wet labels differ from registered benchmark"
        )


def coverage(times, readings, labels, storm):
    minutes = {t + h + k for t in times for h in HORIZONS for k in OFFSETS}
    valid = minutes.intersection(readings)
    targets = np.asarray(times)[:, None] + np.asarray(HORIZONS)
    return {
        "distinct_scored_targets": int(np.unique(targets[labels >= 0]).size),
        "minutes_requested": len(minutes),
        "minutes_present": len(valid),
        "minutes_positive": sum(readings[t] > 0 for t in valid),
        "observed_storms": int(np.unique(storm[storm > 0]).size),
        "leads": {
            str(h): {
                "missing": int(np.sum(y < 0)),
                "classes": np.bincount(y[y >= 0], minlength=5).tolist(),
                "observed_storms": int(np.unique(ids[ids > 0]).size),
            }
            for h, y, ids in zip(HORIZONS, labels.T, storm.T, strict=True)
        },
    }


def run(directory, cache, output):
    with redirect_stdout(sys.stderr):
        from build import wet_episodes

    bench = Benchmark(directory)
    gauge = ROOT / "research/32-maximum/gauge.csv.gz"
    dagan, digests = dagan_minutes(station_packets(cache, output))
    digests[gauge.name] = checksum(gauge)
    expected_digests = json.loads(
        Path(__file__).with_name("inventory.json").read_bytes()
    )["sha256"]
    if digests != expected_digests:
        raise ValueError("Ground-truth input differs from frozen inventory")
    data = {
        "coast": coast_minutes(gauge, bench.manifest["relabel_gauge_sha256"]),
        "dagan": dagan,
        "kfar": {},
    }
    episodes = {name: wet_episodes(series) for name, series in data.items()}
    report = {
        "target_id": TARGET,
        "benchmark": CONTENT_SHA256,
        "sha256": digests,
        "pixels": {name: radar_cell(*point) for name, point in POINTS.items()},
    }
    arrays = []
    for split in ("train", "eval"):
        times, expected = calendar(bench, split)
        report[split] = {"issues": len(times)}
        groups = []
        for name in POINTS:
            y, events = aligned(times, data[name], episodes[name])
            if name == "coast":
                verify_coast(y, expected)
            report[split][name] = coverage(times, data[name], y, events)
            groups.append((y, events))
        arrays.append(
            (times, *[np.stack(a, axis=1) for a in zip(*groups, strict=True)])
        )
    issue, labels, storm = (np.concatenate(a) for a in zip(*arrays, strict=True))
    if np.any(np.diff(issue) <= 0):
        raise ValueError("Nonchronological splits")
    with NamedTemporaryFile(dir=output, prefix="truth-", delete=False) as stream:
        np.savez_compressed(
            stream,
            issue=issue * 60,
            names=list(POINTS),
            pixels=list(report["pixels"].values()),
            labels=labels,
            storm=storm,
            train=np.arange(len(issue)) < report["train"]["issues"],
            benchmark=CONTENT_SHA256,
        )
    Path(stream.name).replace(output / "truth.npz")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("cache", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.data, args.cache, OUT), indent=2, sort_keys=True))
