"""Build the decision table shared by the private reader and public Worker."""
import argparse
import json
from pathlib import Path
import sys

from decisions import best_threshold, evaluate
from promote import load_archive
from score import LEADS, checksum

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "59-local"))
from train import historical, recent, splits
import numpy as np
from nowcast import predict


def now_threshold():
    issue, x, local, y, weights = historical()
    test = splits(issue)[2]
    rows = []
    for design, observed, labels, w in ((x[test], local[test], y[test], weights[test]), recent()):
        wet, _ = predict(design[:, 1]**2, design[:, 2], design[:, 3], observed[:, 1], observed[:, 3])
        if not np.array_equal(w, w.astype(int)) or (w <= 0).any():
            raise ValueError("Expected positive integer sampling weights")
        rows.extend((float(p), bool(label)) for p, label in zip(
            np.repeat(wet, w.astype(int)), np.repeat(labels, w.astype(int)), strict=True))
    return best_threshold(rows)


def table(capture):
    result = {}
    for name, leads in (("coast", LEADS), ("grid", (0, *LEADS))):
        report = json.loads((capture / f"{name}.json").read_text())
        path = capture / f"{name}.json.gz"
        decisions = evaluate(load_archive(path), leads, 0)
        if checksum(path) != report["archive_sha256"] or report["decisions"] != decisions:
            raise ValueError("Decision report does not match the forecast archive")
        result[name] = dict(model=decisions["model"], thresholds={
            lead: row["release_threshold"] for lead, row in decisions["leads"].items()
        })
    # Future grid leads retain their deployed models. Now uses the Phase 59 fit.
    result["grid"]["model"] = "regional_phase59"
    result["grid"]["thresholds"]["0"] = now_threshold()
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    args = parser.parse_args()
    print(json.dumps(table(args.capture), indent=2, sort_keys=True))
