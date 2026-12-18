"""Reconstruct both regional decisions from fixed issue-time features and centered labels."""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(HERE.parent / "66-coast-transfer")]
import decision66
from decisions import best_threshold, counts
from rain_target import TARGET, labels
from score import checksum

from serving import transitions

MODEL = "regional_transitions_v1"
PRIOR = HERE.parent / "64-regional"


def read(path):
    return json.loads(path.read_bytes())


def pairs(y, w, p):
    return list(zip(np.repeat(p, w).tolist(), np.repeat(y, w).tolist(), strict=True))


def score(p, wet, weights):
    return float(np.average((p - wet) ** 2, weights=weights))


def eligible_extension(extra, j, last):
    # A single issue can already be scored at +15 while its +60 target
    # was still unobserved at the historical export boundary.
    window = extra["readings"][:, j]
    if np.any(np.diff(extra["issue"]) <= 0):
        raise ValueError("Unordered receipt issues")
    if np.any(~np.isnan(window) & (~np.isfinite(window) | (window < 0))):
        raise ValueError("Invalid receipt reading")
    return (extra["issue"] > last) & np.isfinite(window).all(axis=1)


def evaluate(h, data):
    stamp = data["issue"]
    n = len(stamp)
    values = data["readings"]
    w = data["weight"]
    split = data["split"]
    old = data["current"]
    candidate = data["candidate"]
    features = data["features"]
    if (
        not n
        or stamp.shape != (n,)
        or np.any(stamp % 300)
        or np.any(np.diff(stamp) <= 0)
        or values.shape != (n, 5)
        or features.shape != (n, {15: 24, 30: 12}[h])
        or w.shape != (n,)
        or not np.issubdtype(w.dtype, np.integer)
        or (w < 1).any()
        or split.shape != (n,)
        or not np.isin(
            split, ["validation", "gap", "historical", "receipt", "extension"]
        ).all()
        or any(
            p.shape != (n,) or not np.all((p >= 0) & (p <= 1)) for p in (old, candidate)
        )
    ):
        raise ValueError("Invalid regional panel")
    y = labels(values.ravel(), np.arange(n) * 5 + 2)
    if (y < 0).any():
        raise ValueError("Incomplete centered label")
    with np.load(PRIOR / f"lead{h}.npz") as base:
        k = len(base["issue"])
        for field in ("issue", "split", "weight", "readings"):
            np.testing.assert_array_equal(data[field][:k], base[field])
        np.testing.assert_array_equal(old[:k], base["p"])
        if h == 30:
            np.testing.assert_array_equal(features[:k], base["features"][:, 1:])
    if not (split[k:] == "extension").all() or not (w[k:] == 1).all():
        raise ValueError("Non-receipt extension")
    actual = (
        transitions.blend15(old, transitions.neural_probability(features))
        if h == 15
        else transitions.conditional(features)
    )
    # Preserve the original probability at exact decision ties across BLAS builds.
    np.testing.assert_allclose(candidate, actual, rtol=0, atol=1e-10)
    test = np.isin(split, ["historical", "receipt", "extension"])
    valid = split == "validation"
    wet = y > 0
    summary = {}
    for name, mask in {
        "original": test & (split != "extension"),
        "pooled": test,
        "receipts": np.isin(split, ["receipt", "extension"]),
        "extension": split == "extension",
    }.items():
        row = {
            "n": int(mask.sum()),
            "wet": int(wet[mask].sum()),
            "weighted": int(w[mask].sum()),
        }
        for key, p in (("current", old), ("candidate", candidate)):
            cut = best_threshold(pairs(wet[valid], w[valid], p[valid]))
            row[key] = {
                "brier": score(p[mask], wet[mask], w[mask]),
                "unweighted": float(np.mean((p[mask] - wet[mask]) ** 2)),
                "validation_threshold": cut,
                "alerts": counts(pairs(wet[mask], w[mask], p[mask]), cut),
            }
        summary[name] = row
    historical = read(HERE.parent / "68-transfer/results.json")["leads"][str(h)][
        "pooled"
    ]
    for key, method in (("current", "current"), ("candidate", "mixture")):
        np.testing.assert_allclose(
            summary["original"][key]["brier"],
            historical["scores"][method]["brier"],
            rtol=0,
            atol=1e-10,
        )
    require_win(summary["pooled"])
    rows = pairs(wet, w, candidate)
    cutoff = best_threshold(rows)
    np.testing.assert_array_equal(actual >= cutoff, candidate >= cutoff)
    return {
        "panels": summary,
        "n": n,
        "threshold": cutoff,
        "refit": counts(rows, cutoff),
    }


def require_win(panel):
    if not panel["candidate"]["brier"] < panel["current"]["brier"]:
        raise ValueError("Regional challenger did not win")


def policy():
    policy = decision66.release()
    if policy != read(HERE.parent / "unified/thresholds-v4.json"):
        raise ValueError("Unexpected incumbent policy")
    policy["grid"]["model"] = MODEL
    policy["coast"]["predictor"] = "station_grid_v5"
    report = {
        "target_id": TARGET,
        "model": MODEL,
        "fit": checksum(transitions.FIT_PATH),
        "base": checksum(ROOT / "serving/regional.json"),
        "selection": checksum(HERE.parent / "68-transfer/selection.json"),
        "incumbent": checksum(HERE.parent / "unified/thresholds-v4.json"),
        "leads": {},
    }
    for h in (15, 30):
        path = HERE / f"lead{h}.npz"
        with np.load(path) as data:
            row = evaluate(h, data)
        row["sha256"] = checksum(path)
        row["prior"] = checksum(PRIOR / path.name)
        policy["grid"]["thresholds"][str(h)] = row["threshold"]
        report["leads"][str(h)] = row
    return policy, report


def release():
    result, evidence = policy()
    if evidence != read(HERE / "decision.json"):
        raise ValueError("Regional release receipt differs")
    return result


if __name__ == "__main__":
    print(json.dumps(release(), indent=2, sort_keys=True, allow_nan=False))
