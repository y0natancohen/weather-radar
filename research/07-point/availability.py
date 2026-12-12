"""Evaluate a declared fallback when the forecast's four required radar inputs are unavailable."""

import csv
import gzip
import json
from datetime import datetime

import numpy as np
from panels import HERE, HORIZONS, MIN, TZ
from observations import load_minutes
from tournament import predict


def main():
    labels = load_minutes(HERE / "cache/gauge")
    lock = json.loads((HERE / "lock.json").read_text())
    result = {}
    with gzip.open(HERE / "predictions.csv.gz", "rt") as file:
        predictions = {
            (r["split"], r["scan"], int(r["horizon"]), r["model"]): float(r["p"])
            for r in csv.DictReader(file)
            if r["age"] == "10"
        }
    for split in ("february", "november"):
        design = json.loads((HERE / (split + "-design.json")).read_text())["weights"]
        result[split] = {}
        for h in HORIZONS:
            climatology = float(
                predict([dict(age=10, horizon=h, features={})], lock["climatology"])[0]
            )
            losses = np.zeros(3)
            totals = np.zeros(2)
            missing_wet = 0
            for scan, w in design.items():
                y = int(
                    labels[
                        datetime.strptime(scan, "%Y%m%d%H%M").replace(tzinfo=TZ)
                        + (10 + h) * MIN
                    ]
                    > 0
                )
                key = (split, scan, h)
                missing = key + ("reference",) not in predictions
                if missing:
                    a = b = climatology
                    missing_wet += y
                else:
                    a, b = (predictions[key + (m,)] for m in ("reference", "finalist"))
                totals[int(missing)] += w
                losses += w * (np.array([a, b, climatology]) - y) ** 2
            result[split][h] = dict(
                weighted_coverage=totals[0] / totals.sum(),
                fallback_wet=missing_wet,
                reference_brier=losses[0] / totals.sum(),
                growth_brier=losses[1] / totals.sum(),
                skill=1 - losses[1] / losses[0],
            )
    (HERE / "availability.json").write_text(json.dumps(result, indent=1))
    print({k: v[15] for k, v in result.items()})


if __name__ == "__main__":
    main()
