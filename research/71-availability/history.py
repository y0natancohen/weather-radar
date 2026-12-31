"""Offline v6 Coast-point diagnostics on the Phase 67 receipt calendar."""

import argparse
import base64
import gzip
import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "67-latency"))
import latency
import predictor

from decisions import counts

from research.rain_target import observed

HISTORICAL = json.loads((HERE.parent / "82-quarter/champion.json").read_bytes())
POLICY = json.loads((HERE.parent / "82-quarter/thresholds.json").read_bytes())
radar = latency.radar
grid = radar.grid
LEADS = grid.LIVE_HORIZONS


def late_exact(revisions, issue):
    # Keep the observation schedule fixed even when the decision moves.
    chosen = []
    for age in (25, 20, 15, 10):
        rows = revisions.get(str(issue - age * 60), ())
        valid = [(t, i, h) for i, (t, h) in enumerate(rows) if t <= issue + 120]
        if not valid:
            return None
        chosen.append(max(valid)[2])
    return 0, tuple(chosen)


def plan(revisions, issues):
    choices = {}
    for issue in issues:
        row = radar.freshest(revisions, issue)
        if row is not None and row[0] == 0:
            choices["strict", issue] = row
            continue
        if row is not None:
            choices["advanced", issue] = row
        later = late_exact(revisions, issue)
        if later is not None:
            choices["later", issue] = later
    return choices


def point(frames, extra, issue):
    if extra not in range(4) or len(frames) != 4:
        raise ValueError("Expected four scans aged 10 to 25 minutes")
    slot = datetime.fromtimestamp(issue, UTC)
    if not extra:
        field = grid.build_grid(slot, frames, config=HISTORICAL)
    else:
        # Shift both flow trackers, dual-flow network inputs and growth
        # projections together. Never persist the synthetic grid.
        tr = radar.regional.learned.tr
        trajectory = tr.trajectory
        features = grid.live.features

        def shifted(steps):
            return tuple(k + extra for k in steps)

        with (
            patch.object(
                tr, "trajectory", lambda f, s, *a: trajectory(f, shifted(s), *a)
            ),
            patch.object(grid.live, "features", lambda f, s: features(f, shifted(s))),
        ):
            field = grid.build_grid(slot, frames, config=HISTORICAL)
    x, y = predictor.station_cell(field["grid"])
    p = [lead["wet_probability"][y][x] for lead in field["leads"]]
    return p, field["station_radar_30"]


def run(job):
    issue, extra, images = job
    return point([radar.decode(raw) for raw in images], extra, issue)


def replay(path):
    data = json.loads(gzip.decompress(radar.verified(path, radar.LEDGER)))
    schedule = radar.schedule()
    issues = [t for t, _ in schedule["issues"] if t >= schedule["holdout_start"]]
    choices = plan(data["radar"], issues)
    prior = {}
    for kind, t in list(choices):
        if kind == "advanced":
            old = latency.previous_slot(data["radar"], t)
            if old is not None:
                prior[t] = old
                choices["strict", old] = radar.freshest(data["radar"], old)
    images = {h: base64.b64decode(v, validate=True) for h, v in data["images"].items()}
    jobs = [
        (t, k, [images[h] for h in hashes]) for (_, t), (k, hashes) in choices.items()
    ]
    with ProcessPoolExecutor(max_workers=3) as pool:
        scores = dict(zip(choices, pool.map(run, jobs, chunksize=8), strict=True))
    ages = Counter(
        10 + 5 * k for (kind, _), (k, _) in choices.items() if kind == "advanced"
    )
    return issues, prior, scores, ages


def verify_strict(scores, strict):
    for j, h in enumerate(LEADS[1:], 1):
        stage, key = (
            ("70-dual-hour", "p") if h == 60 else ("69-regional-release", "candidate")
        )
        with np.load(HERE.parent / stage / f"lead{h}.npz") as archive:
            idx = np.searchsorted(archive["issue"], strict)
            np.testing.assert_array_equal(archive["issue"][idx], strict)
            expected = archive[key][idx]
        actual = np.array([scores["strict", t][0][j] for t in strict])
        np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=0)
        cutoff = POLICY["grid"]["thresholds"][str(h)]
        np.testing.assert_array_equal(actual >= cutoff, expected >= cutoff)


def matched(score, station):
    grid_p, base30 = score
    p15, p30, p60 = station
    return [
        grid_p[0],
        p15,
        predictor.wet30(p30, base30),
        predictor.wet60(p60, grid_p[3]),
    ]


def metrics(p, wet, now, threshold):
    loss = (p - wet) ** 2
    slices = {}
    for name, mask in {
        "wet": wet,
        "dry": ~wet,
        "onset": (now == 0) & wet,
        "continuation": (now > 0) & wet,
        "clearance": (now > 0) & ~wet,
        "stays_dry": (now == 0) & ~wet,
    }.items():
        if mask.any():
            slices[name] = dict(n=int(mask.sum()), brier=float(loss[mask].mean()))
    return dict(
        n=len(p),
        wet=int(wet.sum()),
        brier=float(loss.mean()),
        mean_probability=float(p.mean()),
        calibration_bias=float((p - wet).mean()),
        **counts(zip(p, wet, strict=True), threshold),
        slices=slices,
    )


def paired_delta(minutes, targets, loss_change):
    from importlib import import_module

    transfer = import_module("research.62-radar-tracking.transfer")
    start = min(minutes) // 60
    mm = np.full(max(minutes) // 60 - start + 1, np.nan)
    for t, amount in minutes.items():
        mm[t // 60 - start] = amount
    groups, _ = transfer.clusters(mm, targets // 60 - start, start)
    return dict(
        storms=len(np.unique(groups[groups > 0])),
        delta=float(loss_change.mean()),
        interval=transfer.interval(groups, np.ones(len(groups)), loss_change),
        omit_storm=[
            float(loss_change[groups != group].mean())
            for group in np.unique(groups[groups > 0])
            if np.any(groups != group)
        ],
    )


def predictions(arm, product, lead, keys, prior, scores, station):
    original = lead + 15 if arm == "prior" else lead
    cutoff = POLICY[product]["thresholds"][str(original)]
    j = LEADS.index(original)
    values = []
    for t in keys:
        if arm == "prior":
            source = prior[t]
            if source + original * 60 != t + lead * 60:
                raise ValueError("Forecast targets differ")
            p = scores["strict", source][0]
        else:
            score = scores[arm, t]
            p = score[0] if product == "grid" else matched(score, station[t])
        values.append(p[j])
    return np.array(values), cutoff


def summarize(issues, prior, scores, ages):
    schedule = radar.schedule()
    minutes = dict(schedule["minutes"])
    station = dict(schedule["issues"])
    if len(minutes) != len(schedule["minutes"]) or len(station) != len(
        schedule["issues"]
    ):
        raise ValueError("Duplicate observation or issue")
    cohorts = {
        k: [t for t in issues if (k, t) in scores]
        for k in ("strict", "advanced", "later")
    }
    verify_strict(scores, cohorts["strict"])
    overlap = sorted(set(cohorts["advanced"]) & set(cohorts["later"]))
    exact = [t for t, old in prior.items() if t - old == 15 * 60]
    result = dict(scheduled=len(issues), previous=len(prior), scan_age_minutes=ages)
    pairs = {"exact": ("prior", "advanced"), "overlap": ("later", "advanced")}
    for cohort, times in {**cohorts, "overlap": overlap, "exact": exact}.items():
        report = result[cohort] = {"issues": len(times)}
        arms = pairs[cohort] if cohort in pairs else (cohort,)
        for h in LEADS:
            if cohort == "exact" and h not in (0, 15):
                continue
            truth = {t: observed(minutes, t + h * 60, unit=60) for t in times}
            keys = [t for t in times if truth[t] is not None]
            wet = np.array([truth[t] > 0 for t in keys])
            current = [observed(minutes, t, unit=60) for t in keys]
            now = np.array([-1 if y is None else y for y in current])
            row = report[h] = {"missing": len(times) - len(keys)}
            for product in ("grid", "coast"):
                if product == "coast" and (h == 0 or cohort == "exact"):
                    continue
                losses = []
                for arm in arms:
                    p, cutoff = predictions(
                        arm, product, h, keys, prior, scores, station
                    )
                    row[f"{product}_{arm}"] = metrics(p, wet, now, cutoff)
                    losses.append((p - wet) ** 2)
                if len(losses) == 2:
                    row[f"{product}_paired"] = paired_delta(
                        minutes, np.array(keys) + h * 60, losses[1] - losses[0]
                    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ledger", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    report = summarize(*replay(args.ledger))
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
