"""Score the fixed blend and reproduce its release policy from aggregate evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
SERVING = RESEARCH.parent / "serving"
PREV = RESEARCH / "72-five-minute"
sys.path[:0] = [str(RESEARCH), str(PREV)]
from rain_target import TARGET, require_target

LEADS = [5, 10, 20, 25, 35, 40, 45, 50, 55]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def compare(data, motion):
    import models72 as m
    import numpy as np

    np.testing.assert_array_equal(m.LEAD, LEADS)
    m.check_probability(motion, data.y.shape)
    linear = m.mix(data.prob, m.FRACTION)
    half = (linear + motion) / 2

    def score(rows):
        labels = data.y[rows]
        weights = data.weight[rows, None] * (labels >= 0)
        result = {"issues": int(rows.sum()), "complete": (labels >= 0).sum(0).tolist()}
        for key, p in (("linear", linear), ("half", half)):
            brier = np.average((p[rows] - (labels > 0)) ** 2, axis=0, weights=weights)
            result[key] = {"mean": float(brier.mean()), "brier": brier.tolist()}
        return result

    eligible = data.split != 0
    return {
        "validation": score(data.split == 1),
        "test": score(data.split == 2),
        "receipts": score((data.split == 2) & data.receipt),
        "thresholds": m.cutoff(data.subset(eligible), half[eligible]),
    }


def evaluate(bank, replay):
    import models72 as m
    import numpy as np

    for track, files in (
        ("regional", ["regional.npz", "spatial.npz"]),
        ("coast", ["coast.npz"]),
    ):
        hashes = json.loads((PREV / f"{track}-manifest.json").read_bytes())["sha256"]
        for name in files:
            if digest(bank / name) != hashes[name]:
                raise ValueError(f"Unknown panel {name}")
    grid = m.Panel.load(bank / "regional.npz")
    coast = m.Panel.load(bank / "coast.npz")
    with np.load(bank / "spatial.npz") as archive, np.load(replay) as matched:
        np.testing.assert_array_equal(archive["issue"], grid.issue)
        np.testing.assert_array_equal(matched["issue"], coast.issue)
        _, a, b = np.intersect1d(grid.issue, coast.issue, return_indices=True)
        np.testing.assert_allclose(
            archive["spatial_flow"][a], matched["motion"][b], rtol=0, atol=1e-6
        )
        return {
            "target_id": TARGET,
            "model": "tel_aviv_unified_v7",
            "fit": digest(SERVING / "timeline_motion.json"),
            "leads": LEADS,
            "grid": compare(grid, archive["spatial_flow"]),
            "coast": compare(coast, matched["motion"]),
        }


def release(report):
    require_target(report)
    config = json.loads((RESEARCH / "unified/champion-v7.json").read_bytes())
    if (
        report["fit"] != digest(SERVING / "timeline_motion.json")
        or report["leads"] != LEADS
        or report["model"] != config["model"]
        or config["model"] != "tel_aviv_unified_v7"
        or config["grid"] != "regional_transitions_v3"
        or config["predictor"] != "station_grid_v7"
    ):
        raise ValueError("Unexpected five-minute champion")
    policy = json.loads((RESEARCH / "unified/thresholds-v6.json").read_bytes())
    policy["grid"]["model"] = config["grid"]
    policy["coast"]["predictor"] = config["predictor"]
    for product in ("grid", "coast"):
        evidence = report[product]
        for sample in ("validation", "test"):
            scores = evidence[sample]
            for name in ("half", "linear"):
                values = scores[name]["brier"]
                if (
                    len(values) != len(LEADS)
                    or not all(0 <= x <= 1 for x in values)
                    or not math.isclose(
                        scores[name]["mean"], sum(values) / len(LEADS), abs_tol=1e-14
                    )
                ):
                    raise ValueError("Invalid equal-lead score")
            if not scores["half"]["mean"] < scores["linear"]["mean"]:
                raise ValueError(f"Blend lost on {product} {sample}")
        if not all(0 <= p <= 1 for p in evidence["thresholds"]):
            raise ValueError("Invalid signal threshold")
        policy[product]["thresholds"].update(
            zip(map(str, LEADS), evidence["thresholds"], strict=True)
        )
    return policy


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluate", nargs=2, type=Path, metavar=("BANK", "REPLAY"))
    args = parser.parse_args()
    if args.evaluate:
        result = evaluate(*args.evaluate)
    else:
        sys.path.insert(0, str(RESEARCH / "82-quarter"))
        from release82 import release_policy

        historical = release(json.loads((HERE / "decision.json").read_bytes()))
        result = release_policy(historical)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
