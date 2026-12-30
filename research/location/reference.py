"""Verify and export the existing Coast decision archive on the registered evaluation keys."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research"))
from unified.experiment import CONTENT_SHA256, LEADS, benchmark_rows


def build(directory, destination):
    rows, _ = benchmark_rows(directory)
    rows.sort(key=lambda r: (r.issue, r.lead))
    issues = np.unique([r.issue for r in rows])
    if [(r.issue, r.lead) for r in rows] != [(t, h) for t in issues for h in LEADS]:
        raise ValueError("Incomplete or duplicate control forecasts")
    thresholds = json.loads((ROOT / "research/unified/thresholds-v1.json").read_bytes())
    if (thresholds["grid"]["model"], thresholds["coast"]["model"]) != (
        "regional_phase59_smooth",
        "coast_motion_25_v1",
    ):
        raise ValueError("Rebuild comparisons against the new release")
    np.savez(
        destination,
        benchmark=CONTENT_SHA256,
        issue=issues,
        coast=np.array([r.probabilities["coast"] for r in rows]).reshape(-1, 3),
        grid=np.array([r.probabilities["grid"] for r in rows]).reshape(-1, 3),
        phase43=np.array([r.phase43 for r in rows]).reshape(-1, 3, 5),
        labels=np.array([r.label for r in rows]).reshape(-1, 3),
        now=np.array([-1 if r.now is None else r.now for r in rows[::3]]),
        grid_thresholds=[thresholds["grid"]["thresholds"][str(h)] for h in (0, *LEADS)],
        coast_thresholds=[thresholds["coast"]["thresholds"][str(h)] for h in LEADS],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    build(args.directory, args.destination)
