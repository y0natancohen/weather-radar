"""Record a deadline-checked +15 timing correction from the same images as a live radar issue."""
import argparse
import csv
from datetime import UTC, datetime
import gzip
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "16-forward"))
import shadow
import phase_error as phase

LOCK = HERE / "phase-lock.json"
LOCK_HASH = "5f63868b8a071c4bcf5aab706558f727d165017fc43e6af99af9cd766549283c"


def projection(paths):
    frames = [shadow.forecast.radar_image(p) for p in paths]
    if any(frame is None for frame in frames):
        raise ValueError("Unsupported input radar image")
    fields = shadow.forecast.features(frames, tuple(range(1, 15)))
    y, x = shadow.forecast.winter.Y, shadow.forecast.winter.X
    return {lead: float(fields["combined"][lead // 5 - 1, y, x]) for lead in (20, 25, 35)}


def paired(paths, lock):
    values = projection(paths)
    sign, confidence = phase.phase(paths)
    row = dict(horizon=15, growth=values[25], directed=values[{-1:20, 0:25, 1:35}[sign]],
               sign=sign, conf=confidence)
    growth = float(phase.g.base([row], "finalist")[0])
    shifted = float(phase.g.base([dict(row, growth=row["directed"])], "finalist")[0])
    scale = .5 if sign > 0 else 1.
    expected = growth + lock["weight"][0] * scale * (shifted - growth)
    actual = float(phase.predict([row], lock["winner"], lock["weight"])[0])
    if lock["winner"] != "unit" or not np.isclose(expected, actual, rtol=0, atol=1e-12):
        raise ValueError("Frozen correction differs from online arithmetic")
    return dict(growth=growth, corrected=actual, projected=values, sign=sign, confidence=confidence)


def historical_check(lock):
    points = phase.POINT
    files = phase.extract.index_images((*phase.extract.RADAR_FOLDERS, *phase.extract.ENRICHED, points/"cache/radar"))
    scans = {}
    with gzip.open(points/"selection-features.csv.gz", "rt") as stream:
        for row in csv.DictReader(stream):
            lead = int(row["scan_lead"])
            if lead in (20,25,35):
                scans.setdefault(row["scan"], {})[lead] = float(row["growth"])
    checked = {}
    for scan, archived in sorted(scans.items(),key=lambda pair: -np.ptp(list(pair[1].values()))):
        paths = [files[k] for k in phase.extract.input_stamps(scan)]
        sign, _ = phase.phase(paths)
        if sign == 0 or sign in checked:
            continue
        pred = paired(paths, lock)
        delta = max(abs(v - archived[k]) for k, v in pred["projected"].items())
        if delta > 1e-5 or abs(pred["growth"] - pred["corrected"]) <= 1e-6:
            raise ValueError(f"Historical field or correction parity failed at {scan}: {delta}")
        checked[sign] = dict(scan=scan, max_field_difference=delta, **pred)
        if len(checked) == 2:
            return checked
    raise ValueError("Missing nonconstant historical test for one timing direction")


def run(stamp, parity):
    if shadow.forecast.digest(LOCK) != LOCK_HASH:
        raise ValueError("Phase correction lock changed")
    lock = json.loads(LOCK.read_text())
    if parity:
        print(json.dumps(historical_check(lock), indent=2))
        return
    if stamp is None:
        start = datetime.now(UTC)
        issue = start.replace(second=0, microsecond=0) + (5 - start.minute % 5) * shadow.MIN
        stamp = issue.strftime("%Y%m%dT%H%MZ")
        shadow.run()
    destination = HERE/f"phase-live-{stamp}.json"
    if destination.exists():
        print(destination, json.loads(destination.read_text())["status"])
        return
    report_path = shadow.HERE/"shadow"/(stamp+".json")
    receipt = json.loads(report_path.read_text())
    issue = datetime.fromisoformat(receipt["issue"])
    report = dict(issue=receipt["issue"], target=(issue+15*shadow.MIN).isoformat(),
                  model_sha256=LOCK_HASH, source_sha256=shadow.forecast.digest(report_path))
    now = lambda: datetime.now(UTC)
    if receipt["status"] != "recorded before issue" or now() >= issue:
        report["status"] = "source unavailable before issue"
    else:
        keys = shadow.forecast.winter.input_stamps(receipt["scan"])
        paths = [shadow.HERE/"cache/shadow"/stamp/(k+".png") for k in keys]
        for key, path in zip(keys, paths, strict=True):
            entry = receipt["receipts"][key]
            if not entry["ok"] or datetime.fromisoformat(entry["receipt"]) >= issue or shadow.forecast.digest(path) != entry["sha256"]:
                raise ValueError(f"Unverified source image {key}")
        pred = paired(paths, lock)
        if abs(pred["growth"] - receipt["predictions"]["15"]["growth"]) > 1e-10:
            raise ValueError("Operational baseline parity failed")
        report.update(status="recorded before issue", prediction=pred, inputs={k:receipt["receipts"][k] for k in keys},
                      live=receipt["predictions"]["15"]["live"])
    recorded = now()
    report["recorded_at"] = recorded.isoformat()
    if recorded >= issue and "prediction" in report:
        del report["prediction"]
        report["status"] = "computation missed deadline"
    with NamedTemporaryFile("w", dir=HERE, delete=False) as output:
        json.dump(report, output, indent=2, allow_nan=False)
    temporary = Path(output.name)
    try:
        if "prediction" in report and now() >= issue:
            raise ValueError("Deadline passed before publication")
        os.link(temporary, destination)
    finally:
        temporary.unlink()
    print(destination, report["status"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stamp", nargs="?")
    parser.add_argument("--historical-check", action="store_true")
    args = parser.parse_args()
    run(args.stamp, args.historical_check)
