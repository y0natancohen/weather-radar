"""Replay the regional Brier decision and fit release cutoffs without retraining."""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
from scipy.special import softmax

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BENCHMARK = HERE.parent / "coast-benchmark"
sys.path[:0] = [str(BENCHMARK), str(ROOT / "serving"), str(HERE.parent)]
from calibration import horizon_models
from champion import predict
from decisions import best_threshold, counts
from rain_target import labels, require_target
from release_thresholds import table
from score import LEADS, checksum

MODEL = "regional_phase64_horizons"
START = datetime(2026, 1, 1, tzinfo=ZoneInfo("Asia/Jerusalem")).timestamp()


def release_rows(data, beta, summary, control):
    issue, weights = data["issue"], data["weight"]
    x, p = data["features"], data["p"]
    n = len(issue)
    if (
        issue.shape != (n,)
        or not n
        or (np.diff(issue) <= 0).any()
        or issue[0] - 25 * 60 < START
        or (issue % 300).any()
        or weights.shape != (n,)
        or (weights <= 0).any()
        or (weights != weights.astype(int)).any()
        or data["readings"].shape != (n, 5)
        or x.shape != (n, len(beta))
        or p.shape != (n,)
        or data["split"].shape != (n,)
        or not np.isin(
            data["split"], ["validation", "historical", "receipt", "gap"]
        ).all()
        or not np.isfinite(x).all()
        or not ((p >= 0) & (p <= 1)).all()
    ):
        raise ValueError("Invalid regional decision data")
    y = labels(data["readings"].ravel(), np.arange(n) * 5 + 2)
    if (y < 0).any():
        raise ValueError("Incomplete centered observations")
    # Keep the original float at threshold ties, even if a different BLAS
    # evaluates the same linear map a few ulps away.
    np.testing.assert_allclose(
        1 - softmax(x @ beta, axis=1)[:, 0], p, rtol=0, atol=1e-12
    )
    test = np.isin(data["split"], ["historical", "receipt"])
    if test.sum() != summary["n"] or weights[test].sum() != summary["weighted"]:
        raise ValueError("Mismatched evaluation population")
    loss = np.average((p[test] - (y[test] > 0)) ** 2, weights=weights[test])
    scores = summary["scores"]
    if not np.isclose(loss, scores["candidate"]["brier"], rtol=0, atol=1e-12):
        raise ValueError("Candidate differs from scored forecasts")
    baseline = np.array(
        [
            predict(control, float(value) ** 2)["probabilities"][0]
            for value in x[test, 1]
        ]
    )
    prior = np.average((1 - baseline - (y[test] > 0)) ** 2, weights=weights[test])
    if not np.isclose(prior, scores["grid"]["brier"], rtol=0, atol=1e-12):
        raise ValueError("Reference differs from scored forecasts")
    return list(
        zip(
            np.repeat(p, weights.astype(int)).tolist(),
            np.repeat(y > 0, weights.astype(int)).tolist(),
            strict=True,
        )
    )


def freeze(directory):
    for h in LEADS:
        with np.load(directory / f"{h}.npz") as data:
            keys = ("issue", "features", "p", "readings", "split", "weight")
            np.savez_compressed(HERE / f"lead{h}.npz", **{k: data[k] for k in keys})


def policy():
    fit = ROOT / "serving/regional.json"
    model = json.loads(fit.read_bytes())
    report = json.loads((HERE / "results.json").read_bytes())
    require_target(model)
    require_target(report)
    if checksum(fit) != report["model_sha256"]:
        raise ValueError("Regional model differs from evaluated fit")
    result = table(BENCHMARK / "decisions-20261217", spatial=True)
    result["grid"]["model"] = MODEL
    evidence = {}
    controls = horizon_models()
    scores = [report["leads"][str(h)]["pooled"]["scores"] for h in LEADS]
    if not sum(v["candidate"]["brier"] for v in scores) < sum(
        v["grid"]["brier"] for v in scores
    ):
        raise ValueError("Regional candidate did not improve mean Brier")
    for h in LEADS:
        key = str(h)
        summary = report["leads"][key]["pooled"]
        path = HERE / f"lead{h}.npz"
        with np.load(path) as data:
            rows = release_rows(data, model["coefficients"][key], summary, controls[h])
        cutoff = best_threshold(rows)
        result["grid"]["thresholds"][key] = cutoff
        evidence[key] = {
            "sha256": checksum(path),
            "threshold": cutoff,
            "refit": counts(rows, cutoff),
        }
    return result, evidence


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", type=Path)
    args = parser.parse_args()
    if args.freeze:
        freeze(args.freeze)
    thresholds, evidence = policy()
    receipt = HERE / "decision.json"
    if args.freeze:
        receipt.write_text(json.dumps(evidence, indent=2, allow_nan=False) + "\n")
    if json.loads(receipt.read_bytes()) != evidence:
        raise ValueError("Regional threshold decision changed")
    print(json.dumps(thresholds, indent=2, sort_keys=True))
