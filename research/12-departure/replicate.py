"""Evaluate the frozen departure model on previously studied periods after the selection gate."""
import csv
from datetime import date, timedelta
import gzip
import hashlib
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "11-gauge"
sys.path.insert(0, str(PREVIOUS))
import trial as gauge_trial


def module_at(name, path):
    spec = spec_from_file_location(name, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


previous = module_at("gauge_replication", PREVIOUS / "replicate.py")
departure = module_at("departure", HERE / "trial.py")


def phase_seven(split, observations):
    rows, planned = previous.phase_seven(split, observations)
    with gzip.open(previous.POINT / f"{split}-features.csv.gz", "rt") as stream:
        lagged = {r["scan"]: float(r["lag5"]) for r in csv.DictReader(stream)
                  if r["scan_lead"] == "25"}
    for row in rows:
        row["lag5"] = lagged[row["scan"]]
    return rows, planned


def evaluate(rows, bounds, planned, lock, gauge_lock, observations):
    targets = [previous.target(r["scan"]) for r in rows]
    days = [t.astimezone(previous.ZONE).date() for t in targets]
    start, end = map(date.fromisoformat, bounds)
    if len(set(targets)) != len(rows) or min(days) < start or max(days) >= end:
        raise ValueError("Dates outside the registered panel or duplicate targets")
    X, availability = departure.matrix(rows, observations, delay=20)
    p = dict(growth=previous.base(rows, "finalist"), live=previous.base(rows, "reference"),
             fraction=gauge_trial.predict(rows, gauge_lock, observations, delay=20),
             challenger=departure.predict(rows, lock, observations, delay=20))
    summary = gauge_trial.evaluate(rows, p, availability, observations)
    weights = np.array([r["w"] for r in rows])
    y = np.array([r["y"] for r in rows])
    losses = {key: (pred-y)**2 for key, pred in p.items()}
    blocks = [(d-start).days//2 for d in days]
    for ref in ("growth", "fraction"):
        sums = np.zeros((((end-start).days+1)//2, 4))
        errors = np.column_stack([np.ones(len(y)), losses[ref], losses["live"], losses["challenger"]])
        np.add.at(sums, blocks, weights[:, None]*errors)
        gains = previous.gain_intervals([sums])
        summary["gain_vs_"+ref] = gains["reference"]
        summary["gain_vs_live"] = gains["climatology"]
    summary["planned"] = planned
    for i, t in enumerate(targets):
        if t.astimezone(previous.ZONE).strftime("%Y%m%d%H%M") == "202503070650":
            summary["previous_march_error"] = dict(
                target=t.astimezone(previous.ZONE).isoformat(), y=int(y[i]), weight=int(weights[i]),
                probabilities={k: float(v[i]) for k,v in p.items()},
                radar_trend=rows[i]["growth"]-rows[i]["lag5"], available_history=bool(availability[i]),
                gauge_mm={str(j): observations.get(t+timedelta(minutes=j)) for j in range(-5,6)})
    return summary


def main():
    lock_path = HERE / "lock.json"
    lock = json.loads(lock_path.read_text())
    gauge_lock = json.loads((PREVIOUS/"lock.json").read_text())
    obs = previous.load_minutes(previous.POINT/"cache/gauge")
    rows, n = phase_seven("selection", obs)
    actual = evaluate(rows, previous.DATES["selection"], n, lock, gauge_lock, obs)["gain_vs_growth"]["brier_gain"]
    expected = json.loads((HERE/"selection.json").read_text())["20"]["15"]["gain_vs_growth"]["brier_gain"]
    if abs(actual-expected) > 1e-12:
        raise ValueError("Frozen selection gain changed")
    if actual <= 0:
        raise SystemExit("Selection failed; replication panels unopened")
    report = {}
    for split in ("february","november"):
        rows, n = phase_seven(split, obs)
        report[split] = evaluate(rows, previous.DATES[split], n, lock, gauge_lock, obs)
    archive = previous.FUSION/"new-epoch.csv.gz"
    manifest = json.loads((previous.FUSION/"new-epoch-summary.json").read_text())
    if hashlib.sha256(archive.read_bytes()).hexdigest() != manifest["csv_sha256"]:
        raise ValueError("Previously fixed archive changed")
    observations = previous.load_minutes(cache=previous.FUSION/"cache/epoch/gauge")
    archive_rows = previous.load_csv(archive)
    for split, bounds in manifest["periods"].items():
        counts = manifest["counts"][split]
        rows = [r for r in archive_rows if r["horizon"] == 15 and r["split"] == split]
        if len(rows) != counts["supported_wet"] + counts["supported_dry"]:
            raise ValueError(f"Unexpected support for {split}")
        report[split] = evaluate(rows, bounds, counts["sample_wet"]+counts["sample_dry"],
                                 lock, gauge_lock, observations)
    result = dict(lock_sha256=hashlib.sha256(lock_path.read_bytes()).hexdigest(),
                  reused_periods=True, delay_minutes=20, panels=report)
    (HERE/"replication.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    main()
