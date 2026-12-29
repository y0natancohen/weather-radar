"""Build the decision table shared by the private reader and public Worker."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys

from decisions import best_threshold, evaluate
from binary_replay import load_archive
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


def table(capture, *, spatial=False):
    if spatial:
        directory = HERE.parent / "coast-transfer"
        sys.path.insert(0, str(directory))
        from coast_spatial import MODEL
        from now_replay import check_decision
        now = check_decision()

    result = {}
    for name, leads in (("coast", LEADS), ("grid", (0, *LEADS))):
        folder = directory / "decision" if spatial and name == "coast" else capture
        report = json.loads((folder / f"{name}.json").read_text())
        path = folder / f"{name}.json.gz"
        archive = load_archive(path)
        if spatial and name == "coast":
            raw = gzip.decompress((folder / "predictions.csv.gz").read_bytes())
            digest = hashlib.sha256(raw).hexdigest()
            if (archive["model"] != MODEL or archive["benchmark_sha256"] != digest
                    or report["candidate_sha256"] != digest
                    or not report["candidate_brier"] < report["incumbent_brier"]):
                raise ValueError("Motion release does not match the winning submission")
        decisions = evaluate(archive, leads, 0)
        if checksum(path) != report["archive_sha256"] or report["decisions"] != decisions:
            raise ValueError("Decision report does not match the forecast archive")
        result[name] = dict(model=decisions["model"], thresholds={
            lead: row["release_threshold"] for lead, row in decisions["leads"].items()
        })
    # Only Now changes in the grid product.
    result["grid"]["model"] = now["model"] if spatial else "regional_phase59"
    result["grid"]["thresholds"]["0"] = now["release_threshold"] if spatial else now_threshold()
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--spatial", action="store_true", help="Use the motion and smoothed Now decision archives")
    args = parser.parse_args()
    print(json.dumps(table(args.capture, spatial=args.spatial), indent=2, sort_keys=True))
