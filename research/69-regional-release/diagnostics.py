"""Score regional probabilities with unchanged Phase 64 conditional intensity shares."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import softmax

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(HERE.parent / "65-transitions")]
from decision69 import eligible_extension
from panel import HORIZONS, t

from serving import transitions


def metrics(p, shares, y, w):
    if not np.all((p >= 0) & (p <= 1)):
        raise ValueError("Invalid probability")
    wet = y > 0
    distribution = np.column_stack([1 - p, p[:, None] * shares])
    residual = np.cumsum(distribution - np.eye(5)[y], axis=1)[:, :4]
    losses = {"brier": (p - wet) ** 2, "rps": np.mean(residual**2, axis=1)}
    bins = np.minimum((p * 10).astype(int), 9)
    bias = np.bincount(bins, weights=w * (p - wet))
    summary = {
        "mean_probability": np.average(p, weights=w),
        "signed_bias": np.average(p - wet, weights=w),
        "ece_10_equal_width_bins": np.abs(bias).sum() / w.sum(),
        **{key: np.average(values, weights=w) for key, values in losses.items()},
    }
    return summary, losses


def paired(delta, groups, w, wet):
    omitted = [
        np.average(delta[groups != g], weights=w[groups != g])
        for g in np.unique(groups[wet])
    ]
    return {
        "delta": np.average(delta, weights=w),
        "paired_95": t.interval(groups, w, delta),
        "omit_one_wet_storm_range": [min(omitted), max(omitted)],
    }


def evaluate(j, h, panel, neural, extra, coefficients):
    m = panel["test"][:, j]
    with np.load(HERE.parent / f"64-regional/lead{h}.npz") as base:
        test = np.isin(base["split"], ["historical", "receipt"])
        np.testing.assert_array_equal(base["issue"][test], panel["issue"][m] * 60)
        np.testing.assert_array_equal(base["weight"][test], panel["weights"][m])
        logits = base["features"][test] @ coefficients[str(h)]
        np.testing.assert_allclose(
            1 - softmax(logits, axis=1)[:, 0],
            panel["current"][m, j],
            atol=1e-10,
            rtol=0,
        )
        use = eligible_extension(extra, j, base["issue"][-1])
        extra = {
            key: extra[key][use]
            for key in (
                "issue",
                "readings",
                "current",
                "features60",
                "neural60",
                "shares",
            )
        }
        shares = np.vstack([softmax(logits[:, 1:], axis=1), extra["shares"][:, j]])
        readings = np.vstack([base["readings"][test], extra["readings"][:, j]])
    np.testing.assert_allclose(shares.sum(axis=1), 1, atol=1e-10, rtol=0)
    y = t.labels(readings.ravel(), np.arange(len(readings)) * 5 + 2)
    np.testing.assert_array_equal(y[: m.sum()], panel["labels"][m, j + 1])
    if (y < 0).any():
        raise ValueError("Incomplete evaluation")
    issue = np.r_[panel["issue"][m] * 60, extra["issue"]]
    if np.any(np.diff(issue) <= 0):
        raise ValueError("Overlapping evaluation issues")
    w = np.r_[panel["weights"][m], np.ones(len(extra["issue"]), int)]
    old = np.r_[panel["current"][m, j], extra["current"][:, j]]
    if h == 60:
        candidate = np.r_[neural["nn_dual"][m, j], extra["neural60"]]
        features = transitions.neural_features(panel["x"][m], panel["tracks"][m])[:, j]
        actual = transitions.neural_probability(
            np.vstack([features, extra["features60"]])
        )
        np.testing.assert_allclose(candidate, actual, atol=1e-10, rtol=0)
    else:
        with np.load(HERE / f"lead{h}.npz") as release:
            keep = np.isin(release["split"], ["historical", "receipt", "extension"])
            for key, expected in (
                ("issue", issue),
                ("readings", readings),
                ("weight", w),
                ("current", old),
            ):
                np.testing.assert_array_equal(release[key][keep], expected)
            candidate = release["candidate"][keep]
    # The supplement lacks a continuous gauge record for identifying storm breaks.
    groups = panel["groups"][m, j]
    groups = np.r_[groups, np.full(len(extra["issue"]), groups[-1])]
    current, baseline = metrics(old, shares, y, w)
    challenger, losses = metrics(candidate, shares, y, w)
    return {
        "n": len(y),
        "weighted": int(w.sum()),
        "wet_rate": np.average(y > 0, weights=w),
        "clusters": len(np.unique(groups)),
        "wet_storms": len(np.unique(groups[y > 0])),
        "current": current,
        "candidate": challenger,
        "candidate_minus_current": {
            key: paired(values - baseline[key], groups, w, y > 0)
            for key, values in losses.items()
        },
    }


def run(panel_dir, latest):
    coefficients = json.loads((ROOT / "serving/regional.json").read_bytes())[
        "coefficients"
    ]
    with (
        np.load(panel_dir / "panel.npz") as panel,
        np.load(panel_dir / "neural/predictions.npz") as neural,
        np.load(latest) as extra,
    ):
        np.testing.assert_array_equal(panel["issue"], neural["issue"])
        result = {
            "bootstrap": "5000 paired storm/day draws, seed 62. Extension grouped with last original cluster.",
            "candidates": {
                "15": "blend15",
                "30": "conditional",
                "60": "nn_dual (exploratory)",
            },
            "leads": {
                str(h): evaluate(j, h, panel, neural, extra, coefficients)
                for j, h in enumerate(HORIZONS)
            },
        }
    (HERE / "diagnostics.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--latest", type=Path, required=True)
    args = parser.parse_args()
    run(args.panel, args.latest)
