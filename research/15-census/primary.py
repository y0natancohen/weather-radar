"""Evaluate the already-frozen weather-block correction at the single +15-minute target."""
import csv
from datetime import datetime
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
MODEL = HERE.parent / "14-dense"
sys.path.insert(0, str(MODEL))
import storm

LOCK = "72b0de4e99ae2cbb72bc74cf3b051c43c646855a303c871039cd8d79f0e06f6e"
REF_LOCK = "56cc479e519b2660838368dedca3331f961a5be6bef00cbb672ed4816f501f7f"


def main():
    lock = MODEL / "lock.json"
    if sha256(lock.read_bytes()).hexdigest() != LOCK or sha256((HERE.parent/"07-point/lock.json").read_bytes()).hexdigest() != REF_LOCK:
        raise ValueError("Frozen model has changed")
    observations = storm.g.load_minutes(cache=HERE.parent / "13-winter/cache/gauge")
    end = datetime(2025,3,2,tzinfo=storm.g.ZONE)
    rows = []
    planned = labelled = wet_planned = 0
    with gzip.open(HERE / "predictions.csv.gz","rt") as stream:
        for item in csv.DictReader(stream):
            target = storm.g.issue_time(item["scan"]) + 15*storm.g.MINUTE
            if target >= end:
                continue
            planned += 1
            amount = observations.get(target)
            if amount is None:
                continue
            labelled += 1
            y = int(amount > 0)
            wet_planned += y
            if item["supported"] == "1":
                rows.append(dict(scan=item["scan"], w=1, horizon=15, y=y, live=float(item["live15"]),
                                 growth=float(item["growth15"]), lag5=float(item["lag15"])))
    metrics = storm.evaluate(rows,observations,json.loads(lock.read_text()),("2025-01-05","2025-03-02"))
    output = dict(lock_sha256=LOCK, planned=planned, labelled=labelled, wet_before_radar=wet_planned, metrics=metrics)
    (HERE / "primary.json").write_text(json.dumps(output,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
