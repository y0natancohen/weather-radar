"""Verify the frozen gauge challenger on four previously studied periods."""
import csv
from datetime import UTC, date, datetime, timedelta
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
POINT = HERE.parent / "07-point"
FUSION = HERE.parent / "08-point"
sys.path[:0] = [str(FUSION), str(POINT)]
from judge import load_csv
from judge_point import DATES, ZONE, gain_intervals
from mixtures import base
from observations import load_minutes
import trial


def target(scan):
    return (datetime.strptime(scan, "%Y%m%d%H%M").replace(tzinfo=ZONE)
            .astimezone(UTC) + timedelta(minutes=25))


def phase_seven(split, observations):
    design = json.loads((POINT / f"{split}-design.json").read_text())["weights"]
    supported = json.loads((POINT / f"{split}-supported.json").read_text())
    rows = []
    with gzip.open(POINT / f"{split}-features.csv.gz", "rt") as f:
        for row in csv.DictReader(f):
            if row["scan_lead"] == "25":
                scan = row["scan"]
                rows.append(dict(scan=scan, horizon=15, w=design[scan],
                                 y=int(observations[target(scan)] > 0),
                                 live=float(row["live"]), growth=float(row["growth"])))
    if sorted(r["scan"] for r in rows) != sorted(supported):
        raise ValueError(f"{split} supported origins changed")
    return rows, len(design)


def evaluate(rows, dates, planned, lock, observations, delay=10):
    if len({r["scan"] for r in rows}) != len(rows):
        raise ValueError("Duplicate radar scan")
    w = np.array([r["w"] for r in rows], float)
    y = np.array([r["y"] for r in rows], float)
    times = [target(r["scan"]) for r in rows]
    if not np.array_equal(y, [observations[t] > 0 for t in times]):
        raise ValueError("Frozen target and measured rain disagree")
    probs = dict(growth=base(rows, "finalist"), live=base(rows, "reference"),
                 gauge=trial.predict(rows, lock, observations, delay=delay))
    losses = {name: np.square(p - y) for name, p in probs.items()}
    models = {}
    for name, p in probs.items():
        if not np.all((p > 0) & (p < 1)):
            raise ValueError(f"Invalid probability for {name}")
        nll = -np.log(np.where(y, p, 1 - p))
        models[name] = dict(brier=np.average(losses[name], weights=w),
                            nll=np.average(nll, weights=w),
                            mean_probability=np.average(p, weights=w),
                            wet_brier=np.average(losses[name][y == 1], weights=w[y == 1]),
                            dry_brier=np.average(losses[name][y == 0], weights=w[y == 0]))
    days = [t.astimezone(ZONE).date() for t in times]
    start, end = map(date.fromisoformat, dates)
    if min(days) < start or max(days) >= end:
        raise ValueError("Target outside panel dates")
    blocks = np.zeros((((end - start).days + 1) // 2, 4))
    sums = w[:, None] * np.column_stack([np.ones(len(w)), *losses.values()])
    np.add.at(blocks, [(d - start).days // 2 for d in days], sums)
    gains = gain_intervals([blocks])
    i = int(np.argmax(w * (losses["gauge"] - losses["growth"])))
    cutoff = times[i] - timedelta(minutes=15 + delay)
    history = [observations.get(cutoff - timedelta(minutes=j)) for j in range(30)]
    case = dict(scan=rows[i]["scan"], target=times[i].astimezone(ZONE).isoformat(),
                y=int(y[i]), weight=w[i], growth=probs["growth"][i], challenger=probs["gauge"][i],
                cutoff=cutoff.astimezone(ZONE).isoformat(), wet_last30=sum(v > 0 for v in history) if None not in history else None,
                gauge_mm_by_minute_offset={str(j): observations.get(times[i] + timedelta(minutes=j)) for j in range(-5, 6)},
                weighted_brier_contribution=w[i] * (losses["gauge"][i] - losses["growth"][i]) / w.sum())
    return dict(n=len(rows), largest_weighted_regression=case, planned=planned, wet=int(y.sum()),
                complete_gauge_history=int(trial.matrix(rows, observations, delay=delay)[1].sum()),
                wet_days=len({d for d, wet in zip(days, y) if wet}),
                weighted_prevalence=np.average(y, weights=w), models=models,
                gains=dict(growth=gains["reference"], live=gains["climatology"]))


def evaluate_panel(rows, dates, planned, lock, observations):
    primary = evaluate(rows, dates, planned, lock, observations)
    primary["delay_sensitivity"] = {
        str(delay): evaluate(rows, dates, planned, lock, observations, delay)
        for delay in (20, 40)
    }
    return primary


def main():
    lock_path = HERE / "lock.json"
    lock = json.loads(lock_path.read_text())
    obs = load_minutes(POINT / "cache/gauge")
    # Recompute the registered gate before opening replication inputs.
    selection, planned = phase_seven("selection", obs)
    check = evaluate(selection, DATES["selection"], planned, lock, obs)
    actual = check["gains"]["growth"]["brier_gain"]
    expected = json.loads((HERE / "selection.json").read_text())["10"]["15"]["gain_vs_growth"]["brier_gain"]
    if abs(actual - expected) > 1e-12:
        raise ValueError("Fixed selection gain does not match frozen model")
    if actual <= 0:
        raise SystemExit("Selection did not improve; replication remains unopened")
    report = {}
    for split in ("february", "november"):
        rows, n = phase_seven(split, obs)
        report[split] = evaluate_panel(rows, DATES[split], n, lock, obs)
    archive = FUSION / "new-epoch.csv.gz"
    manifest = json.loads((FUSION / "new-epoch-summary.json").read_text())
    if hashlib.sha256(archive.read_bytes()).hexdigest() != manifest["csv_sha256"]:
        raise ValueError("New epoch archive no longer matches its frozen manifest")
    obs = load_minutes(cache=FUSION / "cache/epoch/gauge")
    epoch_rows = load_csv(archive)
    for split, dates in manifest["periods"].items():
        counts = manifest["counts"][split]
        rows = [r for r in epoch_rows if r["split"] == split and r["horizon"] == 15]
        if len(rows) != counts["supported_wet"] + counts["supported_dry"]:
            raise ValueError(f"{split} supported origins changed")
        report[split] = evaluate_panel(rows, dates, counts["sample_wet"] + counts["sample_dry"],
                                 lock, obs)
    results = dict(lock_sha256=hashlib.sha256(lock_path.read_bytes()).hexdigest(),
                   panels=report, repeated_historical_periods=True)
    (HERE / "replication.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
