"""Fit the matched Coast decisions from direct wet values on the approved issue panel."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
SERVING = RESEARCH.parent / "serving"
sys.path.insert(0, str(RESEARCH / "coast-benchmark"))
from decisions import best_threshold, counts
from freeze_rate import PANEL_SHA256
from rain_target import RATE_TARGET, rate_labels
from rps_score import CONTRACT, REFERENCE_SHA256, LEADS
from score import checksum

MODEL = "quarter82_spatial"
PREDICTOR = "station_grid_quarter"
FUTURE = LEADS[1:]


def read(path):
    return json.loads(path.read_bytes())


def refit(panel, replay):
    if checksum(panel) != PANEL_SHA256:
        raise ValueError("Unexpected matched Coast panel")
    with np.load(panel) as data, np.load(replay) as forecasts:
        np.testing.assert_array_equal(data["issue"], forecasts["issues"])
        use = data["split"] == 2
        ticks = data["ticks"][use]
        wet = forecasts["direct"][use]
        bars = forecasts["candidate"][use]
        np.testing.assert_array_equal(1 - wet, bars[:, :, 0])
        np.testing.assert_array_equal(bars[:, :, 0], forecasts["v7"][use, :, 0])
        np.testing.assert_allclose(data["mass"][use, :, 0], bars[:, :, 0], rtol=0, atol=1e-7)
        benchmark = data["split"] == 1
        if data["issue"][use].min() <= data["issue"][benchmark].max() + (max(LEADS) + 4) * 60:
            raise ValueError("Overlapping benchmark and threshold minutes")
        submission = dict(CONTRACT, model=MODEL, issues=list(zip(
            data["issue"][benchmark].tolist(), forecasts["candidate"][benchmark][:, np.array(LEADS) // 5].tolist(),
            strict=True,
        )))
    centers = np.arange(len(ticks))[:, None] * ticks.shape[1] + 2 + np.array(FUTURE)
    labels = rate_labels(ticks.ravel() / 10, centers.ravel()).reshape(centers.shape)
    if np.any(labels < 0) or not np.all((wet >= 0) & (wet <= 1)):
        raise ValueError("Incomplete Coast forecast or verification")
    prior = read(RESEARCH / "unified/thresholds-v7.json")["coast"]["thresholds"]
    leads = {}
    for j, h in enumerate(FUTURE):
        rows = list(zip(wet[:, h // 5].tolist(), (labels[:, j] > 0).tolist(), strict=True))
        threshold = best_threshold(rows)
        leads[str(h)] = dict(threshold=threshold, before=counts(rows, prior[str(h)]), after=counts(rows, threshold))
    return dict(model=MODEL, target_id=RATE_TARGET, benchmark_sha256=REFERENCE_SHA256,
                issues=len(ticks), leads=leads), submission


def release_policy(historical):
    if historical != read(RESEARCH / "unified/thresholds-v7.json"):
        raise ValueError("Unexpected v7 threshold evidence")
    expected = dict(read(RESEARCH / "unified/champion-v7.json"), model=MODEL, predictor=PREDICTOR)
    if expected != read(SERVING / "champion.json"):
        raise ValueError("Unexpected quarter-weight configuration")
    report = read(HERE / "cutoffs.json")
    if (report["model"] != MODEL or report["target_id"] != RATE_TARGET
            or report["benchmark_sha256"] != REFERENCE_SHA256 or report["issues"] != 656
            or set(report["leads"]) != set(map(str, FUTURE))):
        raise ValueError("Unexpected Coast cutoff evidence")
    thresholds = historical["coast"]["thresholds"].copy()
    approved = read(HERE / "results.json")["refit"]
    for h, row in report["leads"].items():
        if row["threshold"] != approved[h]["release_threshold"] or row["after"] != approved[h]["refit"]:
            raise ValueError("Direct wet fit differs from reviewed anchor decisions")
        if not 0 <= row["threshold"] <= 1 or row["after"]["f1"] < row["before"]["f1"]:
            raise ValueError("Invalid Coast threshold")
        thresholds[h] = row["threshold"]
    return dict(historical, coast=dict(historical["coast"], predictor=PREDICTOR, thresholds=thresholds))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("panel", "replay", "submission"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    result, candidate = refit(args.panel, args.replay)
    with args.submission.open("x") as stream:
        json.dump(candidate, stream, allow_nan=False)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
