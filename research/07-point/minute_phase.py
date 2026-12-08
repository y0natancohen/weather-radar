"""Sensitivity of frozen point forecasts to individual minute-gauge target shifts."""

import csv
import gzip
import json
from collections import defaultdict
from datetime import datetime, timezone

import numpy as np

from judge_point import DATES, HERE, HORIZONS, MIN, ZONE, block_stats, gain_intervals
from observations import load_minutes
from panels import LEADS

PHASES = (-2, -1, 0, 1, 2)
SPLITS = ("february", "november")
AGE = 10


def census(split, obs):
    start, end = [
        datetime.fromisoformat(s).replace(tzinfo=ZONE).astimezone(timezone.utc)
        for s in DATES[split]
    ]
    origins = []
    at = start + 15 * MIN
    while at + max(LEADS) * MIN < end:
        if all(at + lead * MIN in obs for lead in LEADS):
            origins.append(at)
        at += 5 * MIN
    return origins


def evaluate_times(origins, weights, obs, delta):
    available = [
        (w, obs[t + delta * MIN] > 0)
        for t, w in zip(origins, weights, strict=True)
        if t + delta * MIN in obs
    ]
    w, wet = np.asarray(available).T
    return dict(
        observed=len(available),
        wet=int(wet.sum()),
        wet_rate=float(np.average(wet, weights=w)),
    )


def main():
    obs = load_minutes(extra_dir=HERE / "cache/gauge")
    cases = {k: defaultdict(dict) for k in SPLITS}
    with gzip.open(HERE / "predictions.csv.gz", "rt") as f:
        for r in csv.DictReader(f):
            if r["split"] not in cases or int(r["age"]) != AGE:
                continue
            scan = (
                datetime.strptime(r["scan"], "%Y%m%d%H%M")
                .replace(tzinfo=ZONE)
                .astimezone(timezone.utc)
            )
            key = scan, float(r["w"]), int(r["horizon"])
            cases[r["split"]][key][r["model"]] = float(r["p"])
    results = {}
    blocks = defaultdict(list)
    for split in SPLITS:
        origins = census(split, obs)
        design = json.loads((HERE / (split + "-design.json")).read_text())
        if len(origins) != design["counts"]["eligible"]:
            raise ValueError("Census disagrees with sample design")
        sampled = [
            datetime.strptime(s, "%Y%m%d%H%M")
            .replace(tzinfo=ZONE)
            .astimezone(timezone.utc)
            for s in design["weights"]
        ]
        results[split] = {}
        for h in HORIZONS:
            results[split][str(h)] = {}
            for phase in PHASES:
                lead = AGE + h + phase
                rows = []
                for (scan, w, horizon), models in cases[split].items():
                    if horizon != h:
                        continue
                    target = scan + lead * MIN
                    if target not in obs:
                        continue
                    rows.append(
                        (
                            target.astimezone(ZONE).date(),
                            float(obs[target] > 0),
                            w,
                            False,
                            models["reference"],
                            models["climatology"],
                            models["finalist"],
                        )
                    )
                b = block_stats(rows, split)
                blocks[h, phase].append(b)
                agg = b.sum(axis=0)
                supp = dict(
                    observed=len(rows),
                    wet=int(sum(r[1] for r in rows)),
                    wet_dates=len(set(r[0] for r in rows if r[1])),
                    wet_rate=float(sum(r[1] * r[2] for r in rows) / agg[0]),
                )
                results[split][str(h)][str(phase)] = dict(
                    full_census=evaluate_times(
                        origins, np.ones(len(origins)), obs, lead
                    ),
                    sampled_before_radar=evaluate_times(
                        sampled, design["weights"].values(), obs, lead
                    ),
                    usable=supp,
                    reference_brier=float(agg[1] / agg[0]),
                    finalist_brier=float(agg[3] / agg[0]),
                    gains=gain_intervals([b]),
                )
    results["pooled"] = {
        str(h): {str(phase): gain_intervals(blocks[h, phase]) for phase in PHASES}
        for h in HORIZONS
    }
    primary = json.loads((HERE / "results.json").read_text())["scores"]
    for split in SPLITS:
        for h in HORIZONS:
            if not np.isclose(
                results[split][str(h)]["0"]["finalist_brier"],
                primary[split][str(AGE)][str(h)]["models"]["finalist"]["brier"],
                rtol=1e-12,
                atol=1e-15,
            ):
                raise ValueError(
                    "Zero-shift comparison failed to reproduce registered result"
                )
    (HERE / "phase-results.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )
    lines = [
        "# Minute timing sensitivity for point-time probabilities",
        "",
        "The forecast and its scan-age correction stay fixed. Each row verifies the same forecast against one minute of measured rain, displaced by the stated number of minutes from its intended target. This measures sensitivity to minute alignment. It cannot establish skill for forecasts issued off the original grid. The zero shift reproduces the registered endpoint at every horizon.",
        "",
        "All positive on-grid strata were sampled together with one in thirty other origins. A positive off-grid gauge minute may fall in the less frequently sampled stratum. The weighted rates before and after radar filtering show how much the estimate differs from the full eligible gauge census. Two-day intervals condition on the realized sample. The primary comparison uses +15 minutes and a 10-minute-old scan.",
        "",
        "| Panel | Shift | Wet / supported cases | Wet dates | Full wet rate | Weighted sampled rate before radar | Weighted usable rate | Reference Brier | Finalist Brier | Finalist Brier skill | 95% paired interval for Brier gain |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for split in SPLITS:
        for phase in PHASES:
            s = results[split]["15"][str(phase)]
            g = s["gains"]["reference"]
            u = s["usable"]
            lo, hi = g["ci"]
            lines.append(
                f"| {split} | {phase:+} | {u['wet']} / {u['observed']} | {u['wet_dates']} | "
                f"{s['full_census']['wet_rate']:.2%} | {s['sampled_before_radar']['wet_rate']:.2%} | {u['wet_rate']:.2%} | "
                f"{s['reference_brier']:.6f} | {s['finalist_brier']:.6f} | {g['brier_skill']:+.1%} | {lo:+.6f} to {hi:+.6f} |"
            )
    lines += [
        "",
        "Each column of [phase-results.json](phase-results.json) includes all five forecast horizons, with stratified paired intervals pooled across periods. Off-grid results are exploratory.",
    ]
    (HERE / "phase-report.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
