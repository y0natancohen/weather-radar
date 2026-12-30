"""Replay the matched v6 point on the Phase 70 issue schedule."""

from __future__ import annotations

import argparse
import base64
import csv
import gzip
import hashlib
import io
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from functools import lru_cache
from itertools import chain
from pathlib import Path

import numpy as np

RESEARCH = Path(__file__).resolve().parents[1]
ORIGINAL_PATH = sys.path.copy()
sys.path.insert(0, str(RESEARCH / "70-dual-hour"))
import decision70 as release
from predictor import CONFIG, load_predictor
from rain_target import TARGET, labels
from score import LEADS, Scorer, checksum, read_values

sys.path.insert(0, str(RESEARCH / "69-regional-release"))
from benchmark69 import grid, jobs

sys.path.insert(0, str(RESEARCH / "62-radar-tracking"))
from transfer import clusters, design

sys.path.insert(0, str(RESEARCH / "coast-transfer"))
import panel59  # noqa: F401 - project() imports panel59 lazily in spawned workers.
from now_replay import project

# Spawned workers must not inherit the legacy research scripts’ module search order.
sys.path[:] = ORIGINAL_PATH

EARLY = "e4ad684589e1e5c529bfad3fab305d5dc3a15926d2680e018d425dc6851d85e4"
GAUGE = RESEARCH / "32-maximum/gauge.csv.gz"


def outcomes(issue, readings):
    if (np.diff(issue) <= 0).any() or (issue % 300).any():
        raise ValueError("Expected increasing five-minute UTC issues")
    start = issue[0] // 60 - 1440
    stop = issue[-1] // 60 + 1501
    mm = np.full(stop - start, np.nan)
    for t, value in readings:
        i = t // 60 - start
        if 0 <= i < len(mm):
            if t % 60 or not np.isfinite(value) or value < 0:
                raise ValueError("Invalid verification minute")
            if np.isfinite(mm[i]) and mm[i] != value:
                raise ValueError("Conflicting verification minute")
            mm[i] = value
    index = issue // 60 - start
    target = index[:, None] + np.arange(0, 61, 5)
    return labels(mm, target.ravel()).reshape(target.shape), clusters(mm, index, start)[
        0
    ]


def historical(bench):
    if checksum(GAUGE) != bench.manifest["relabel_gauge_sha256"]:
        raise ValueError("Changed v2 gauge")
    with gzip.open(GAUGE, "rt") as stream:
        for row in csv.DictReader(stream):
            yield (
                int(datetime.fromisoformat(row["target"]).timestamp()),
                float(row["mm"]),
            )


def frames_as_of(t, radar, images):
    frames = []
    for age in (25, 20, 15, 10):
        versions = radar[t - age * 60]
        eligible = [digest for received, digest in versions if received <= t]
        if not eligible:
            raise ValueError("Missing on-time frame")
        digest = eligible[-1]
        raw = base64.b64decode(images[digest], validate=True)
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError("Radar checksum mismatch")
        frames.append(raw)
    return frames


@lru_cache(maxsize=12)
def decode(frame):
    return grid.live.image_fields(
        io.BytesIO(frame) if isinstance(frame, bytes) else frame
    )


def replay(job):
    stamp, paths, station = job
    snapshot = grid.build_grid(
        datetime.fromtimestamp(stamp, UTC), [decode(p) for p in paths]
    )
    model = CONFIG["coast"]
    expert = {
        "station": "coast",
        "model": model,
        "leads": [
            {"lead_minutes": h, "wet_probability": p, "model": model}
            for h, p in zip(LEADS, station, strict=True)
        ],
    }
    load_predictor().apply_station(snapshot, expert, snapshot["station_radar_30"])
    x, y = snapshot["coast_cell"]
    result = []
    for row in snapshot["leads"]:
        wet = row["wet_probability"][y][x]
        shares = row["wet_shares"][y][x]
        result.append([1 - wet, *(wet * share for share in shares)])
    return result


def read_ledger(path, digest):
    if checksum(path) != digest:
        raise ValueError("Unknown radar export")
    with gzip.open(path) as stream:
        return json.load(stream)


def shares65(path, issue):
    if (
        checksum(path)
        != "77f7ca5ecacbf60e746fb68b2618eaaa0c2193955e41fd71bf2245b3766eb281"
    ):
        raise ValueError("Changed Phase 65 Coast features")
    with np.load(path) as f:
        m = f["test"]
        np.testing.assert_array_equal(f["issue"][m] * 60, issue)
        x, tracks = f["x"][m], f["tracks"][m]
    rows = {h: design(x, j)[1] for j, h in enumerate(LEADS)}
    for j in (1, 2):
        rows[LEADS[j]] = np.column_stack([rows[LEADS[j]], tracks[:, j, j]])
    return grid.regional._probabilities(rows)


def now_probability(issue, tasks, workers):
    directory = RESEARCH / "coast-transfer"
    table = directory / "now_predictions.csv.gz"
    if checksum(table) != release.read(directory / "now_replay.json")["archive_sha256"]:
        raise ValueError("Changed Now release")
    with gzip.open(table) as f:
        stamps, p = np.loadtxt(f, delimiter=",").T
    _, selected, source = np.intersect1d(issue, stamps * 60, return_indices=True)
    now = np.full(len(issue), np.nan)
    now[selected] = p[source]
    missing = np.flatnonzero(~np.isfinite(now))
    print("Reconstructing", len(missing), "Now forecasts", flush=True)
    with ProcessPoolExecutor(workers) as pool:
        results = list(pool.map(project, [tasks[i][1] for i in missing], chunksize=12))
    now[missing] = np.array(results)[:, -1]
    return now


def distribution(issue, n, tasks, expected, panel, workers):
    now = now_probability(issue, tasks, workers)
    prob = np.column_stack([now, expected])
    base = shares65(panel, issue[:n])
    original = release.study.load_archive(release.study.MOTION / "coast.json.gz")
    stamps, _, radar, _ = release.study.receipts(original)
    with np.load(release.HERE / "lead60.npz") as data:
        early = np.isin(data["issue"], stamps)
        extra = np.isin(data["new_issue"], issue[n:])
        idx = np.r_[data["times"], data["issue"][early], data["new_issue"][extra]]
        np.testing.assert_array_equal(idx, issue)
        point = np.vstack(
            [data["features"], data["x"][early], data["new_features60"][extra]]
        )
        shares = grid.nowcast.predict(*point[:, 3:8].T)[1]
        for j, h in enumerate(LEADS):
            np.testing.assert_allclose(
                base[h][0], data["base"][:, j], atol=1e-8, rtol=0
            )
        regional = np.stack(
            [
                np.vstack([base[h][1], radar[h][1], data["new_shares"][extra, j]])
                for j, h in enumerate(LEADS)
                if h != 15
            ],
            axis=1,
        )
    motion = np.array([p for _, _, p in tasks])
    weights = np.array(
        [release.predictor.REGIONAL_WEIGHT_30, release.predictor.REGIONAL_WEIGHT_60]
    )
    station = np.array([load_predictor().station_shares[h] for h in LEADS])
    wet = np.empty((len(issue), 4, 4))
    wet[:, 0] = shares * now[:, None]
    wet[:, 1] = station[0] * motion[:, 0, None]
    # The two experts assign different wet probabilities. Blend class masses.
    contribution = motion[:, 1:] * (1 - weights)
    wet[:, 2:] = (
        contribution[..., None] * station[1:]
        + (prob[:, 2:] - contribution)[..., None] * regional
    )
    mass = np.concatenate([1 - prob[..., None], wet], axis=2)
    # Check the archived point reconstruction on dry and high-probability issues in each cohort.
    checks = []
    for start, end in ((0, n), (n, n + len(stamps)), (n + len(stamps), len(issue))):
        intensity = prob[start:end].max(axis=1)
        checks.extend([start + np.argmin(intensity), start + np.argmax(intensity)])
    actual = np.array([replay(tasks[i]) for i in checks])
    print(
        "Maximum v6 class difference on grid checks",
        np.abs(mass[checks] - actual).max(axis=(0, 2)),
    )
    np.testing.assert_allclose(mass[checks], actual, atol=1e-7, rtol=0)
    return mass, prob


def build(v2, recent, latest, panel, workers):
    report, benchmark, receipt = release.comparison(release.HERE / "lead60.npz")
    if (
        report != release.read(release.HERE / "decision.json")
        or CONFIG["model"] != report["model"]
    ):
        raise ValueError("Unexpected v6 release")
    chosen = report["selected"]
    reference = benchmark[chosen][1]
    archive = receipt[chosen][1]
    scorer = Scorer(v2)
    if scorer.truth.keys() != reference.keys():
        raise ValueError("Changed v2-centered issue keys")
    motion = read_values(release.study.MOTION / "predictions.csv.gz", "p_rain")
    tasks = [
        (
            int(datetime.fromisoformat(iso).timestamp()),
            paths,
            [motion[iso, h] for h in LEADS],
        )
        for iso, paths in jobs(scorer.benchmark)
    ]
    n = len(tasks)
    expected = np.array([reference[key] for key in sorted(reference)]).reshape(n, 3)
    truth = np.array([scorer.truth[key] for key in sorted(reference)]).reshape(n, 3)

    early = read_ledger(recent, EARLY)
    late = read_ledger(latest, report["latest"]["source"])
    radar = {int(t): rows for t, rows in early["radar"].items()}
    for t, r, key in late["radar"]:
        if radar.setdefault(t, [[r, key]]) != [[r, key]]:
            raise ValueError("Conflicting radar exports")
    images = early["images"] | late["images"]
    station = dict(
        release.study.load_archive(release.study.MOTION / "coast.json.gz")["issues"]
    )
    station.update(late["coast"])
    tasks.extend(
        (t, frames_as_of(t, radar, images), station[t]) for t, _ in archive["issues"]
    )
    expected = np.vstack([expected, [p for _, p in archive["issues"]]])
    issue = np.array([t for t, _, _ in tasks])
    readings = [(int(t), v) for t, v in early["minutes"].items()]
    readings.extend(
        (t, v) for t, received, v in late["coast_minute"] if received <= late["until"]
    )
    if not set(map(tuple, archive["minutes"])).issubset(readings):
        raise ValueError("Changed receipt observations")
    y, group = outcomes(issue, chain(historical(scorer.benchmark), readings))
    np.testing.assert_array_equal(y[:n, [3, 6, 12]] > 0, truth)
    if (y[:n, [3, 6, 12]] < 0).any():
        raise ValueError("Missing benchmark outcome")
    print(
        "Issues", n, len(issue) - n, "missing by lead", (y < 0).sum(axis=0), flush=True
    )
    mass, prob = distribution(issue, n, tasks, expected, panel, workers)
    np.testing.assert_allclose(mass.sum(axis=-1), 1, atol=1e-12, rtol=0)
    if not ((mass >= 0) & (mass <= 1)).all():
        raise ValueError("Invalid serving mass")
    receipt = np.arange(len(issue)) >= n
    return {
        "issue": issue,
        "prob": prob,
        "label": y,
        "mass": mass,
        "group": group,
        "receipt": receipt,
        "split": np.where(receipt, 2, 1),
        "weight": np.ones(len(issue)),
        "target_id": TARGET,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("v2", "recent", "latest", "panel", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    panel = build(args.v2, args.recent, args.latest, args.panel, args.workers)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(args.output, **panel)
