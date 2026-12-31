"""Audit the historical Coast schedule without assigning new benchmark keys."""

import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from history import AGES, ANCHORS, R, truth, validate_features, validate_stamps

sys.path.insert(0, str(R / "coast-benchmark"))
from build import (
    END,
    OFFSETS,
    clock,
    csv_rows,
    minute,
    scan_issue,
    scan_stamp,
    split_for,
)
from build import iso as iso_minute
from score import Benchmark, checksum


def dates(t, role):
    last = t[role == 1].max()
    start = t[role == 2].min()
    end = t[role == 2].max()
    if start <= last + 64 * 60:
        raise ValueError("Overlapping reference and cutoff targets")
    split = np.array([split_for(int(v // 60)) for v in t])
    return np.select(
        [
            split == "train",
            (split == "eval") & (t <= last),
            split == "eval",
            t < END * 60 - 65 * 60,
            t < start,
            t <= end,
        ],
        [
            "training_period",
            "benchmark_backfill",
            "benchmark_extension",
            "april_guard",
            "before_cutoff_fit",
            "during_cutoff_fit",
        ],
        default="after_cutoff_fit",
    )


def overlap(t, storm, reference):
    radar = t[:, None] - AGES
    target = t[:, None] + ANCHORS * 60
    return {
        "shared_scan": np.isin(radar, radar[reference]).any(1),
        "shared_target": np.isin(target, target[reference]).any(1),
        "shared_storm": (storm > 0) & np.isin(storm, storm[reference]),
    }


def dry_boundary(ticks, epoch, last):
    start = (last - epoch) // 60 + 66
    breaks = np.flatnonzero(np.r_[True, ticks[start:] != 0, True])
    ok = np.flatnonzero(np.diff(breaks) > 1440)
    if not ok.size:
        raise ValueError("No complete dry day after the reference")
    return int(epoch + (start + breaks[ok[0]] + 1440 + 1800) * 60)


def dry_run(ticks, epoch, train_end, test_start):
    # The original builder reserves the complete label tail and forecast lookback.
    start = (train_end - epoch) // 60 + 66
    stop = (test_start - epoch) // 60 - 1800
    if stop <= start:
        return 0
    selection = ticks[start:stop]
    breaks = np.flatnonzero(np.r_[True, selection != 0, True])
    return int(np.max(np.diff(breaks) - 1))


def original_windows(gauge, idx):
    centers = idx[:, None, None] + ANCHORS[None, 1:, None]
    minutes = centers + np.arange(-4, 6)
    return np.where(
        (minutes >= 0) & (minutes < len(gauge)),
        gauge[minutes.clip(0, len(gauge) - 1)],
        -1,
    )


def verify_source(root, coverage, v2):
    reference = Benchmark(v2)
    index = coverage / "full-input-forecast-index.csv"
    manifest = reference.manifest
    if checksum(index) != manifest["source_index_sha256"]:
        raise ValueError("Unrecognized full-input inventory")
    entries = list(csv_rows(index))
    source = [minute(row["issue_utc"]) for row in entries]
    labels = [[int(row[f"rain_{h}m"]) for h in ANCHORS[1:]] for row in entries]
    if len(source) != len(set(source)):
        raise ValueError("Duplicate source key")
    registered = {}
    for role in ("train", "eval"):
        rows = csv_rows(reference.verified(role + ".csv.gz"))
        keys = Counter(minute(r["issue_utc"]) for r in rows)
        if set(keys.values()) != {3}:
            raise ValueError("Incomplete issue in reference")
        registered[role] = set(keys)
    eligible = {v: clock(v, root) for v in source if split_for(v) == "eval"}
    observed = Counter(c for c in eligible.values() if c)
    if observed != manifest["eval_collection"]:
        raise ValueError("Collection record does not reproduce the original calendar")
    if {v for v, name in eligible.items() if name} != registered["eval"]:
        raise ValueError("Benchmark key mismatch")
    if {v for v in source if split_for(v) == "train"} != registered["train"]:
        raise ValueError("Training key mismatch")
    probes = {}
    for path in (coverage / "regular-2026/recovered").glob("*/coverage.json"):
        record = json.loads(path.read_bytes())
        v = scan_issue(path.parent)
        if v in probes:
            raise ValueError("Duplicate seasonal probe")
        complete = (
            record["radar"] == 4
            and record["infrared"] == 2
            and record["metar"] is True
            and record["station_histories_and_surface"] is True
            and record["all_verification_minutes"]
        )
        if not complete:
            probes[v] = "incomplete_probe"
        elif manifest["excluded"][f"Incomplete sounding at {iso_minute(v)}"] == 1:
            probes[v] = "incomplete_sounding"
        else:
            raise ValueError("Unaccounted seasonal probe")
    if Counter(probes.values()) != {"incomplete_probe": 7, "incomplete_sounding": 4}:
        raise ValueError("Seasonal probe inventory changed")
    return registered, source, labels, probes, observed


def radar_status(d, t, folder):
    times, hashes = d["scan_time"], d["scan_sha256"]
    wanted = t[:, None] - AGES
    ix = np.searchsorted(times, wanted)
    np.testing.assert_array_equal(times[ix], wanted)
    receipt = d["scan_received"][ix]
    observed = np.where(
        (receipt > t[:, None]).any(1),
        "late",
        np.where((receipt < 0).any(1), "archive", "on_time"),
    )
    np.testing.assert_array_equal(observed, d["timing"])
    digest = {}
    schedules = []
    for i, issue in enumerate(t // 60):
        name = clock(int(issue), folder)
        schedules.append(name or "unrecorded")
        if not name:
            continue
        directory = folder / (
            ".radar-week"
            if name == "five_minute_collection"
            else "research/07-point/cache/calendar"
        )
        for j, age in enumerate(OFFSETS):
            path = directory / (scan_stamp(int(issue) - age) + ".png")
            if path not in digest:
                digest[path] = checksum(path).encode()
            if digest[path] != hashes[ix[i, j]]:
                raise ValueError("Collection record differs from selected scan")
    return np.array(schedules), ix


def describe(t, y, burst, use, flags):
    complete = (y >= 0).all(1)
    target = t[:, None] + ANCHORS[1:] * 60
    heavy = use[:, None] & complete[:, None] & (y[:, 1:] >= 3)
    return dict(
        issues=int(use.sum()),
        complete=int((use & complete).sum()),
        future_complete=int((use & (y[:, 1:] >= 0).all(1)).sum()),
        wet_future=int((y[use & complete, 1:] > 0).sum()),
        heavy=int(heavy.sum()),
        heavy_times=len(np.unique(target[heavy])),
        bursts=int(burst[use & complete].sum()),
        **{name: int(mask[use].sum()) for name, mask in flags.items()},
    )


def audit(path, raw, coverage, v2, destination):
    expected = json.loads((R / "coast-history/coverage.json").read_bytes())["sha256"]
    if checksum(path) != expected:
        raise ValueError("Unrecognized Coast archive")
    registered, source, labels, probes, observed = verify_source(raw, coverage, v2)
    with np.load(path, allow_pickle=False) as f:
        d = {
            k: f[k]
            for k in f.files
            if k != "scan_png" and not k.startswith(("regional_", "coast_"))
        }
        used = d["matched_split"] > 0
        for k in ("regional_index", "coast_index"):
            used[f[k]] = True
        train = d["issue"][f["coast_index"][~f["coast_test"]]]
    t, role = d["issue"], d["matched_split"]
    validate_stamps(t, 300)
    validate_features(d["x"], len(t))
    np.testing.assert_array_equal(train // 60, sorted(registered["train"]))
    np.testing.assert_array_equal(t[role == 1] // 60, sorted(registered["eval"]))
    for k, v in truth(d, t).items():
        np.testing.assert_array_equal(d[k], v)
    schedule, ix = radar_status(d, t, raw)
    buckets = dates(t, role)
    new = ~used
    is_eval = np.isin(buckets, ["benchmark_backfill", "benchmark_extension"])
    focus = new & (buckets == "benchmark_extension")
    with np.load(path, allow_pickle=False) as f:
        data = memoryview(f["scan_png"])
        for k in np.unique(ix[focus]):
            lo, hi = d["scan_start"][k : k + 2]
            if hashlib.sha256(data[lo:hi]).hexdigest().encode() != d["scan_sha256"][k]:
                raise ValueError("Changed radar bytes")
    inventory = np.isin(t // 60, source)
    clocked = schedule != "unrecorded"
    probe = np.array([probes.get(v, "not_sampled") for v in t // 60])
    if np.any(new & inventory & ((buckets == "training_period") | (is_eval & clocked))):
        raise ValueError(
            "Found a qualifying unassigned source row. Review the schedule."
        )
    epoch = int(d["gauge_start"])
    gauge = d["gauge_tick"]
    idx = (t - epoch) // 60
    missing = np.r_[0, np.cumsum(gauge < 0)]
    ten = original_windows(gauge, idx)
    positions = np.searchsorted(t // 60, source)
    np.testing.assert_array_equal(t[positions] // 60, source)
    if (ten[positions] < 0).any():
        raise ValueError("Missing historical coverage minutes")
    np.testing.assert_array_equal((ten[positions] > 0).any(2), labels)
    flags = {
        "coverage_targets": (ten >= 0).all((1, 2)),
        "inventory": inventory,
        "clock": clocked,
        "clock_and_inventory": clocked & inventory,
        "fixed_probes": probe != "not_sampled",
        "gauge_history": (idx >= 79)
        & (idx - 19 <= len(gauge))
        & (
            missing[(idx - 19).clip(0, len(gauge))]
            == missing[(idx - 79).clip(0, len(gauge))]
        ),
        "all_65_minutes": (d["ticks"] >= 0).all(1),
        **{k: d["timing"] == k for k in ("on_time", "late", "archive")},
    }
    for name, ref in (("benchmark", role == 1), ("cutoff", role == 2)):
        for k, v in overlap(t, d["storm"], ref).items():
            flags[k + "_" + name] = v

    def summary(use):
        return describe(t, d["y"], d["burst"], use, flags)

    def gap(a, b):
        return dry_run(gauge, epoch, a.max(), b.min())

    if gap(train, t[role == 1]) < 1440:
        raise ValueError("Original dry day missing")
    report = {
        "history_sha256": expected,
        "reference_collection": dict(observed),
        "inventory_size": len(source),
        "added": summary(new),
        "periods": {
            name: summary(new & (buckets == name)) for name in np.unique(buckets)
        },
        "evaluation_calendar": summary(new & is_eval),
        "evaluation_clock": summary(new & is_eval & clocked),
        "evaluation_inventory": summary(new & is_eval & inventory),
        "extension_clock": summary(focus & clocked),
        "extension_missing_clock": summary(focus & ~clocked),
        "dry_minutes": {
            "original": gap(train, t[role == 1]),
            "training_backfill_to_benchmark": gap(
                t[buckets == "training_period"], t[role == 1]
            ),
            "original_train_to_backfill": gap(train, t[new & is_eval]),
            "all_backfill": gap(t[buckets == "training_period"], t[new & is_eval]),
            "extension_to_cutoffs": gap(t[focus], t[role == 2]),
        },
    }
    destination.mkdir(exist_ok=True, parents=True)
    with (destination / "issues.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "issue",
                "calendar",
                "schedule",
                "probe",
                "future_complete",
                "complete",
                "storm",
                "heavy",
                "burst",
                *flags,
            ]
        )
        for i in np.flatnonzero(new):
            writer.writerow(
                [
                    t[i],
                    buckets[i],
                    schedule[i],
                    probe[i],
                    (d["y"][i, 1:] >= 0).all(),
                    (d["y"][i] >= 0).all(),
                    d["storm"][i],
                    (d["y"][i, 1:] >= 3).sum(),
                    d["burst"][i].sum(),
                    *[v[i] for v in flags.values()],
                ]
            )
    (destination / "eligibility.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    archive, root, coverage, benchmark, out = map(Path, sys.argv[1:])
    audit(archive, root, coverage, benchmark, out)
