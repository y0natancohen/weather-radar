"""Reconstruct fixed future ensembles at the IMS Coast pixel without fitting on later storms."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import sys
from contextlib import redirect_stdout
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "research"
COAST = R / "coast-transfer/decision"
GRID = R / "coast-benchmark/decisions-20261217"
sys.path[:0] = [
    str(ROOT / "serving"),
    str(R / "coast-benchmark"),
    str(R / "49-coast-combinations"),
]
from calibration import horizon_models
from champion import predict
from decisions import best_threshold, counts, evaluate
from rain_target import observed
from score import CONTENT_SHA256, LEADS, TARGET, Scorer, brier, checksum, read_values


@dataclass(frozen=True)
class Row:
    issue: int
    lead: int
    label: int
    now: int | None
    probabilities: dict[str, float]
    phase43: list[float] | None = None


def combine(grid, coast):
    radar = 4 * grid / (1 + 3 * grid)
    wet = math.sqrt(grid * coast)
    dry = math.sqrt((1 - grid) * (1 - coast))
    decrease = 0.25 * min(0, radar - coast)
    return {
        "grid": grid,
        "coast": coast,
        **{f"grid_{w}": ((100 - w) * coast + w * grid) / 100 for w in (5, 10, 25, 50)},
        "odds4": radar,
        "adjusted_25": 0.75 * coast + 0.25 * radar,
        "raise": coast + 0.1 * max(0, radar - coast),
        "lower": coast + decrease,
        "low_coast": coast + (1 - coast) ** 2 * decrease,
        "high_coast": coast + coast**2 * decrease,
        "weak_echo": coast + 0.01 / (grid + 0.01) * decrease,
        "adjusted10_10": 0.9 * coast + grid / (1 + 9 * grid),
        "sharpen": coast**1.2 / (coast**1.2 + (1 - coast) ** 1.2),
        "log_pool": wet / (wet + dry) if wet + dry else 0.5,
    }


def archive(directory, name, leads):
    report = json.loads((directory / f"{name}.json").read_bytes())
    path = directory / f"{name}.json.gz"
    if checksum(path) != report["archive_sha256"]:
        raise ValueError("Replay digest mismatch")
    with gzip.open(path) as stream:
        data = json.load(stream)
    if evaluate(data, leads, 0) != report["decisions"]:
        raise ValueError("Decision replay differs")
    policy = json.loads((R / "unified/thresholds-v1.json").read_bytes())[name]
    for h in LEADS:
        cutoff = report["decisions"]["leads"][str(h)]["release_threshold"]
        if policy["thresholds"][str(h)] != cutoff:
            raise ValueError("Archived threshold differs from the comparison release")
    if name == "coast" and data["benchmark_sha256"] != report["candidate_sha256"]:
        raise ValueError("Unmatched Coast submission")
    return data


def replay():
    grid = archive(GRID, "grid", (0, *LEADS))
    coast = archive(COAST, "coast", LEADS)
    split = coast["holdout_start"]
    readings = dict(coast["minutes"])
    if split != grid["holdout_start"] or readings != dict(grid["minutes"]):
        raise ValueError("Incompatible labels or time partitions")
    regional = dict(grid["issues"])
    rows = []
    for t, p in coast["issues"]:
        if t not in regional:
            continue
        for j, h in enumerate(LEADS):
            label = observed(readings, t + h * 60, unit=60)
            if label is not None:
                rows.append(
                    Row(
                        t,
                        h,
                        label,
                        observed(readings, t, unit=60),
                        combine(regional[t][j + 1], p[j]),
                    )
                )
    return rows, readings, split


def stamp(iso):
    dt = datetime.fromisoformat(iso)
    if dt.utcoffset() is None or dt.second or dt.microsecond:
        raise ValueError("Expected a timezone-aware minute")
    return int(dt.timestamp())


def benchmark_rows(directory):
    # PySTEPS prints its configuration during import. Reserve stdout for JSON.
    with redirect_stdout(sys.stderr):
        from extra_reference import reference
    scorer = Scorer(directory)
    path = COAST / "predictions.csv.gz"
    document = json.loads((COAST / "coast.json").read_bytes())
    with gzip.open(path) as stream:
        if (
            hashlib.file_digest(stream, "sha256").hexdigest()
            != document["candidate_sha256"]
        ):
            raise ValueError("Coast forecast submission digest mismatch")
    probabilities = read_values(path, "p_rain")
    if brier(scorer.truth, probabilities) != document["candidate_brier"]:
        raise ValueError("Coast replay differs")
    gauge = R / "32-maximum/gauge.csv.gz"
    benchmark = scorer.benchmark
    if checksum(gauge) != benchmark.manifest["relabel_gauge_sha256"]:
        raise ValueError("Coast gauge digest mismatch")
    start = stamp(min(scorer.truth)[0]) - 86400
    end = stamp(max(scorer.truth)[0]) + 2 * 86400
    readings = {}
    with gzip.open(gauge, "rt") as stream:
        for row in csv.DictReader(stream):
            t = stamp(row["target"])
            if start <= t <= end:
                readings[t] = float(row["mm"])
    models = horizon_models()
    rows = []
    with gzip.open(benchmark.verified("eval.csv.gz"), "rt") as stream:
        for row in csv.DictReader(stream):
            key = row["issue_utc"], int(row["lead_min"])
            t, h = stamp(key[0]), key[1]
            label = observed(readings, t + 60 * h, unit=60)
            if label is None or (label > 0) != scorer.truth[key]:
                raise ValueError("Centered verification labels differ")
            with gzip.open(benchmark.verified(row["snapshot"])) as file:
                data = json.load(file)
            if data["issue_utc"] != key[0]:
                raise ValueError("Mismatched issue")
            projection = data["radar_projection"]
            grid = (
                1
                - predict(models[h], projection[LEADS.index(h)][0])["probabilities"][0]
            )
            minute = t // 60
            history = dict(
                zip(range(minute - 79, minute - 19), data["coast_mm"], strict=True)
            )
            dist, _, _ = reference(h, [minute], {minute: projection}, history)
            rows.append(
                Row(
                    t,
                    h,
                    label,
                    observed(readings, t, unit=60),
                    combine(grid, probabilities[key]),
                    dist[0].tolist(),
                )
            )
    return rows, readings


def fitted(rows, split, name):
    return best_threshold(
        [
            (r.probabilities[name], r.label > 0)
            for r in rows
            if r.issue + (max(LEADS) + 2) * 60 < split - 6 * 3600
        ]
    )


def errors(distribution, label):
    if (
        len(distribution) != 5
        or not all(0 <= p <= 1 for p in distribution)
        or not math.isclose(sum(distribution), 1, abs_tol=1e-7)
    ):
        raise ValueError("Invalid intensity probabilities")
    return [(sum(distribution[:j]) - (label < j)) ** 2 for j in range(1, 5)]


def losses(rows, name, shares):
    for r in rows:
        if name == "phase43":
            if r.phase43 is None:
                raise ValueError("Missing Phase 43 reference")
            yield errors(r.phase43, r.label)
        else:
            p = r.probabilities[name]
            yield errors([1 - p, *(p * s for s in shares)], r.label)


def interval(rows, difference):
    # Keep all leads and adjacent targets from one UTC day together.
    days = sorted({r.issue // 86400 for r in rows})
    size = np.zeros((len(days), len(LEADS)))
    sums = np.zeros_like(size)
    for r, value in zip(rows, difference, strict=True):
        key = days.index(r.issue // 86400), LEADS.index(r.lead)
        size[key] += 1
        sums[key] += value
    sample = np.random.default_rng(20261217).integers(len(days), size=(2000, len(days)))
    draws = (sums[sample].sum(axis=1) / size[sample].sum(axis=1)).mean(axis=1)
    return np.quantile(draws, [0.025, 0.975]).tolist()


def by_storm(readings):
    storms = {}
    last = None
    group = 0
    for t in sorted(readings):
        if t - 60 not in readings:
            last = None
        if readings[t] > 0:
            if last is None or t - last > 6 * 3600:
                group += 1
            storms[t] = group
            last = t
    return storms


def diagnostics(rows, readings, diff):
    storms = by_storm(readings)
    dry = {
        day
        for day in {r.issue // 86400 for r in rows}
        if all(readings.get(day * 86400 + i * 60) == 0 for i in range(1440))
    }
    groups = {}
    for r, loss in zip(rows, diff, strict=True):
        keys = []
        if r.label:
            t = r.issue + 60 * r.lead
            group = next(storms[k] for k in range(t - 120, t + 121, 60) if k in storms)
            keys.append(f"wet_storm_{group}")
        if r.now is not None:
            keys.append(
                ("continuing" if r.now else "onset")
                if r.label
                else ("cessation" if r.now else "dry_to_dry")
            )
        if r.issue // 86400 in dry:
            keys.append("complete_dry_issue_date")
        for key in keys:
            groups.setdefault(key, []).append(loss)
    return {k: [len(v), mean(v)] for k, v in groups.items()}


def panel(rows, readings, split=None):
    models = horizon_models()
    policies = json.loads((R / "unified/thresholds-v1.json").read_bytes())
    active = [r for r in rows if split is None or r.issue >= split]
    names = list(active[0].probabilities)
    if active[0].phase43 is not None:
        names.append("phase43")
    scores = {k: {} for k in names}
    coverage = {}
    ordered = []
    for h in LEADS:
        group = [r for r in active if r.lead == h]
        ordered.extend(group)
        coverage[h] = [sum(r.label == i for r in group) for i in range(5)]
        for k in names:
            losses4 = np.mean(list(losses(group, k, models[h][1])), axis=0)
            stats = {
                "brier": losses4[0],
                "rps": losses4.mean(),
                "cumulative": losses4.tolist(),
            }
            if k != "phase43":
                pairs = [(r.probabilities[k], r.label > 0) for r in group]
                stats["mean_probability"] = mean(p for p, _ in pairs)
                stats["brier"] = mean((p - y) ** 2 for p, y in pairs)
                stats["absolute_bias"] = abs(mean(p - y for p, y in pairs))
                if split is not None:
                    cut = fitted([r for r in rows if r.lead == h], split, k)
                    stats["earlier_cutoff"] = cut
                    stats["decisions"] = counts(pairs, cut)
                if k in ("grid", "coast"):
                    stats["release"] = counts(pairs, policies[k]["thresholds"][str(h)])
            scores[k][h] = stats
    for name in names:
        summary = {k: mean(scores[name][h][k] for h in LEADS) for k in ("brier", "rps")}
        if name != "phase43":
            diff = [
                (r.probabilities[name] - (r.label > 0)) ** 2
                - (r.probabilities["coast"] - (r.label > 0)) ** 2
                for r in ordered
            ]
            summary["delta_ci_vs_coast"] = interval(ordered, diff)
            summary["delta_groups_vs_coast"] = diagnostics(ordered, readings, diff)
        scores[name]["mean"] = summary
    return {"classes": coverage, "scores": scores}


def passes(panels, name):
    for panel_name, result in panels.items():
        for h in LEADS:
            new = result["scores"][name][h]
            for k in ("grid", "coast"):
                ref = result["scores"][k][h]
                if not all(new[m] < ref[m] for m in ("brier", "rps", "absolute_bias")):
                    return False
                if not all(
                    a < b
                    for a, b in zip(new["cumulative"], ref["cumulative"], strict=True)
                ):
                    return False
                if panel_name == "holdout":
                    for baseline in ("decisions", "release"):
                        for m in ("precision", "recall", "f1", "fp", "fn"):
                            a, b = new["decisions"][m], ref[baseline][m]
                            if (
                                a is None
                                or b is None
                                or not (a < b if m in ("fp", "fn") else a > b)
                            ):
                                return False
    return True


def run(directory):
    rows, readings, split = replay()
    panels = {
        "benchmark": panel(*benchmark_rows(directory)),
        "december": panel(rows, readings),
        "holdout": panel(rows, readings, split),
    }
    return {
        "target": TARGET,
        "inputs": {
            "submission": json.loads((COAST / "coast.json").read_bytes())[
                "candidate_sha256"
            ],
            "grid_archive": checksum(GRID / "grid.json.gz"),
            "coast_archive": checksum(COAST / "coast.json.gz"),
            "coefficients_15": checksum(R / "37-transitions/lock.json"),
            "coefficients_30_60": checksum(R / "32-maximum/model.json"),
            "release_cutoffs": checksum(R / "unified/thresholds-v1.json"),
        },
        "benchmark": CONTENT_SHA256,
        "split": datetime.fromtimestamp(split, UTC).isoformat(),
        "strict_wins": [k for k in rows[0].probabilities if passes(panels, k)],
        "panels": panels,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    result = run(parser.parse_args().dataset)
    print(json.dumps(result, indent=2, allow_nan=False))
