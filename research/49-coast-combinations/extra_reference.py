"""Reconstruct frozen Coast reference forecasts from archived observations."""

import argparse
import csv
import gzip
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
from PIL import UnidentifiedImageError
from scipy.special import softmax

ROOT = Path(__file__).resolve().parents[2]
RESEARCH = ROOT / "research"
OUTPUT = ROOT / ".radar-week/49"
T0 = datetime.fromisoformat("2026-03-07T00:00:00+02:00")
T1 = datetime.fromisoformat("2026-04-01T00:00:00+02:00")
D0 = datetime.fromisoformat("2026-12-07T00:00:00+02:00")
D1 = datetime.fromisoformat("2026-12-09T00:00:00+02:00")
BOUNDS = {"spring": (T0, T1), "city": (D0, D1)}

sys.path[:0] = [
    str(ROOT),
    str(RESEARCH / "05-sequence"),
    str(RESEARCH / "43-peak"),
    str(RESEARCH / "38-forward"),
]
from features import features
from ground_truth import labels
from live_gauge import _observations
from live_gauge import features as gauge_features

from research.models import (
    CENTER,
    HALF_SCORE,
    UnsupportedFrame,
    cv2,
    image_fields,
    pixel,
)

LEADS = (15, 30, 60)
STEPS = tuple((lead + 10) // 5 for lead in LEADS)
ZONE = ZoneInfo("Asia/Jerusalem")
COAST = (32.058, 34.7588)
LOCK_SHA = "91f45db0c1a6e53676ab965b49d2d567e1deedf88122740b3961a558b9a0621b"
OFFSETS = (25, 20, 15, 10)


def epoch_minute(t):
    return int(t.timestamp()) // 60


def scan_stamp(minute):
    scan = datetime.fromtimestamp(int(minute) * 60, ZONE)
    if scan.replace(fold=0).utcoffset() != scan.replace(fold=1).utcoffset():
        return None
    return scan.strftime("%Y%m%d%H%M")


@lru_cache(maxsize=12)
def radar_frame(path):
    try:
        return image_fields(path)
    except (UnsupportedFrame, UnidentifiedImageError):
        return None
    except OSError as exc:
        if "truncated" not in str(exc).lower():
            raise
        return None


def scan_inventory(roots, stamps):
    paths = defaultdict(set)
    for root in roots:
        if not root.is_dir():
            raise ValueError(f"Radar directory is unavailable: {root}")
        for folder, dirs, files in os.walk(root):
            dirs[:] = [d for d in dirs if d not in (".git", ".venv", "__pycache__")]
            for name in files:
                if name.endswith(".png") and name[:-4] in stamps:
                    path = Path(folder, name)
                    if path.is_file():
                        paths[name[:-4]].add(path.resolve())
    images = {}
    for stamp, copies in paths.items():
        valid = []
        for path in sorted(copies):
            with path.open("rb") as stream:
                if stream.read(8) == b"\x89PNG\r\n\x1a\n":
                    valid.append(path)
        if (
            len(valid) > 1
            and len({hashlib.sha256(p.read_bytes()).digest() for p in valid}) > 1
        ):
            decoded = [(p, radar_frame(p)) for p in valid]
            supported = [(p, frame) for p, frame in decoded if frame is not None]
            if not supported:
                continue
            reference = supported[0][1]
            if any(
                not all(
                    np.array_equal(a, b) for a, b in zip(reference, frame, strict=True)
                )
                for _, frame in supported[1:]
            ):
                continue
            valid = [p for p, _ in supported]
        if valid:
            images[stamp] = valid[0]
    return images


def projection(job):
    issue, paths = job
    frames = [radar_frame(path) for path in paths]
    if any(frame is None for frame in frames):
        return issue, None
    if not any(mask.any() for mask, _ in frames):
        return issue, np.zeros((len(LEADS), 3))
    grids = features(frames, STEPS)
    x, y = (
        coordinate - origin + HALF_SCORE
        for coordinate, origin in zip(pixel(*COAST), CENTER, strict=True)
    )
    rows = [
        (grid[y, x], live[y, x], grid[y - 2 : y + 3, x - 2 : x + 3].max())
        for grid, live in zip(grids["combined"], grids["live"], strict=True)
    ]
    return issue, np.array(rows)


@lru_cache(maxsize=1)
def locked_parameters():
    raw = (RESEARCH / "43-peak/selection.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != LOCK_SHA:
        raise ValueError("Coast reference fit does not match the frozen model")
    return json.loads(raw)["parameters"]


def base_probs(x, lead):
    params = locked_parameters()
    growth, live, nearby, recent, hour, age, missing = x.T
    recent_log, hour_log = np.log1p(recent), np.log1p(hour)
    inputs = {
        "nonlinear": np.column_stack((growth, growth**2, np.sqrt(growth))),
        "interaction": np.column_stack(
            (
                growth,
                live,
                nearby,
                recent_log,
                hour_log,
                age,
                missing,
                growth * recent_log,
                nearby * hour_log,
                growth * live,
            )
        ),
    }
    branches = []
    for name, columns in inputs.items():
        mean, scale, coef = map(np.asarray, params[str((lead, name))])
        design = (columns - mean) / scale
        branches.append(softmax(design @ coef[1:] + coef[0], axis=1))
    return (branches[0] + branches[1]) / 2


def gauge_series(packet):
    with gzip.open(RESEARCH / "32-maximum/gauge.csv.gz", "rt") as stream:
        readings = {
            epoch_minute(datetime.fromisoformat(row["target"])): float(row["mm"])
            for row in csv.DictReader(stream)
        }
    date = datetime.fromisoformat("2026-12-06T00:00:00+02:00")
    patch = _observations(
        packet.read_bytes(), epoch_minute(date), epoch_minute(D1) - 1, datetime.now(UTC)
    )
    for minute, amount in patch.items():
        if minute in readings and readings[minute] != amount:
            raise ValueError(
                f"City gauge packet contradicts archived observations at {minute}"
            )
    readings.update(patch)
    start = min(readings)
    mm = np.full(max(readings) - start + 1, np.nan)
    mm[np.array(list(readings)) - start] = list(readings.values())
    return mm, start, readings


def available_issues(period, mm, start):
    lo, hi = (epoch_minute(day) for day in BOUNDS[period])
    by_lead = {}
    for lead in LEADS:
        issues = np.arange(lo + 210, hi - lead - 5, 5)
        y = labels(mm, issues + lead - start)
        by_lead[lead] = (issues[y >= 0], y[y >= 0])
        print(
            period,
            lead,
            "scheduled",
            len(issues),
            "verified",
            int((y >= 0).sum()),
            flush=True,
        )
    return by_lead


def extract(issues, images):
    counts = Counter()
    jobs = []
    for issue in sorted(issues):
        stamps = [scan_stamp(issue - lag) for lag in OFFSETS]
        if all(stamp in images for stamp in stamps):
            jobs.append((issue, tuple(images[stamp] for stamp in stamps)))
        else:
            counts["missing_or_ambiguous"] += 1
    projections = {}
    cv2.setNumThreads(1)
    with ProcessPoolExecutor(max_workers=3) as pool:
        for issue, result in pool.map(projection, jobs, chunksize=16):
            if result is None:
                counts["unsupported"] += 1
            else:
                projections[issue] = result
    counts["usable"] = len(projections)
    print("Four-scan radar issues", dict(counts), flush=True)
    return projections


def reference(lead, issues, projections, readings):
    index = LEADS.index(lead)
    radar = np.array([projections[t][index] for t in issues])
    gauge = np.array([gauge_features(readings, t) for t in issues])
    x = np.column_stack((radar, gauge))
    active = (radar.max(axis=1) > 0) | (gauge[:, 1] > 0) | (gauge[:, 3] > 0)
    return base_probs(x, lead), active, x


def parity_sample(archive):
    with np.load(archive) as input_file:
        ref = {
            name: input_file[name]
            for name in ("split", "issue", "lead", "y", "reference", "active", "X")
        }
    rng = np.random.default_rng(4901)
    samples = []
    for lead in LEADS:
        wet_radar = ref["X"][:, :3].max(axis=1) > 0
        wet_gauge = ref["X"][:, 4] > 0
        for has_radar, has_gauge in (
            (True, True),
            (True, False),
            (False, True),
            (False, False),
        ):
            rows = np.flatnonzero(
                (ref["split"] == "confirmation")
                & (ref["lead"] == lead)
                & (wet_radar == has_radar)
                & (wet_gauge == has_gauge)
            )
            if len(rows):
                samples.extend(rng.choice(rows, min(len(rows), 20), replace=False))
    return {key: value[samples] for key, value in ref.items()}


def check_parity(parity, projections, mm, start, readings):
    tested = 0
    for lead in LEADS:
        rows = (parity["lead"] == lead) & np.isin(
            parity["issue"] // 60, list(projections)
        )
        issues = parity["issue"][rows] // 60
        expected = parity["X"][rows, :7]
        if (
            not len(issues)
            or not (expected[:, 4] > 0).any()
            or not (expected[:, :3].max(axis=1) > 0).any()
        ):
            raise ValueError(
                f"Parity sample lacks rainy radar and gauge observations at +{lead}"
            )
        p, active, rebuilt = reference(lead, issues, projections, readings)
        np.testing.assert_allclose(rebuilt, expected, atol=2e-5, rtol=0)
        np.testing.assert_allclose(p, parity["reference"][rows], atol=2e-5, rtol=0)
        np.testing.assert_array_equal(active, parity["active"][rows])
        np.testing.assert_array_equal(
            labels(mm, issues + lead - start), parity["y"][rows]
        )
        tested += len(issues)
        print(
            "Parity",
            lead,
            len(issues),
            "maximum probability difference",
            np.max(abs(p - parity["reference"][rows])),
            flush=True,
        )
    print(
        "Archived predictions checked", tested, "of", len(parity["issue"]), flush=True
    )


def write_period(period, by_lead, projections, readings):
    batches = []
    for lead, (issues, labels_at_times) in by_lead.items():
        keep = np.isin(issues, list(projections))
        if not keep.any():
            raise ValueError(f"No four-scan {period} reference forecasts at +{lead}")
        issue = issues[keep]
        y = labels_at_times[keep]
        p, active, _ = reference(lead, issue, projections, readings)
        batches.append(
            {
                "issue": issue * 60,
                "lead": np.full(len(issue), lead),
                "y": y,
                "reference": p,
                "active": active,
                "split": np.full(len(issue), period),
            }
        )
        print(
            period,
            lead,
            "reconstructed",
            len(issue),
            "active",
            int(active.sum()),
            "wet",
            int((y > 0).sum()),
            flush=True,
        )
    data = {
        key: np.concatenate([batch[key] for batch in batches]) for key in batches[0]
    }
    destination = OUTPUT / f"reference-{period}.npz"
    scratch = OUTPUT / "reference-work"
    scratch.mkdir(parents=True, exist_ok=True)
    temp = scratch / f"reference-{period}.part.npz"
    np.savez_compressed(temp, **data)
    temp.replace(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-radar", type=Path, required=True)
    parser.add_argument("--supplemental-radar", type=Path, required=True)
    parser.add_argument("--archived-reference", type=Path, required=True)
    parser.add_argument(
        "--city-gauge-packet",
        type=Path,
        default=ROOT / ".radar-week/48/e10/coast-20261206-09.json",
    )
    args = parser.parse_args()
    mm, start, readings = gauge_series(args.city_gauge_packet)
    parity = parity_sample(args.archived_reference)
    panels = {period: available_issues(period, mm, start) for period in BOUNDS}
    issues = set(parity["issue"] // 60)
    for panel in panels.values():
        for clocks, _ in panel.values():
            issues.update(clocks)
    print("Indexing original and supplemental radar", flush=True)
    stamps = {scan_stamp(issue - lag) for issue in issues for lag in OFFSETS}
    images = scan_inventory(
        (args.original_radar.resolve(), args.supplemental_radar.resolve()), stamps
    )
    projections = extract(issues, images)
    check_parity(parity, projections, mm, start, readings)
    for period, panel in panels.items():
        write_period(period, panel, projections, readings)


if __name__ == "__main__":
    main()
