"""Freeze the short-lead fit on the original panel and newly verified receipts."""

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
from decision69 import (
    HERE,
    PRIOR,
    ROOT,
    decision66,
    eligible_extension,
    policy,
    score,
    transitions,
)
from score import Scorer, checksum


def build(panel, extra, h):
    j = (15, 30).index(h)
    with np.load(PRIOR / f"lead{h}.npz") as base:
        idx = np.searchsorted(panel["issue"] * 60, base["issue"])
        np.testing.assert_array_equal(panel["issue"][idx] * 60, base["issue"])
        np.testing.assert_array_equal(panel["current"][idx, j], base["p"])
        x = (
            transitions.neural_features(panel["x"][idx], panel["tracks"][idx])[:, 0]
            if h == 15
            else base["features"][:, 1:]
        )
        boundary = base["issue"][-1]
        eligible = eligible_extension(extra, j, boundary)
        pending = panel["receipt"] & (panel["issue"] * 60 > boundary)
        np.testing.assert_array_equal(
            panel["issue"][pending] * 60,
            extra["issue"][
                (extra["issue"] > boundary)
                & (extra["issue"] <= panel["issue"][-1] * 60)
            ],
        )
        inputs = np.vstack([x, extra[f"features{h}"][eligible]])
        old = np.r_[base["p"], extra["current"][eligible, j]]
        new = (
            transitions.blend15(old, transitions.neural_probability(inputs))
            if h == 15
            else transitions.conditional(inputs)
        )
        np.testing.assert_allclose(
            new[len(idx) :], extra["candidate"][eligible, j], atol=1e-10, rtol=0
        )
        np.savez_compressed(
            HERE / f"lead{h}.npz",
            issue=np.r_[base["issue"], extra["issue"][eligible]],
            readings=np.vstack([base["readings"], extra["readings"][eligible, j]]),
            weight=np.r_[base["weight"], np.ones(eligible.sum(), int)],
            split=np.concatenate([base["split"], np.full(eligible.sum(), "extension")]),
            features=inputs,
            current=old,
            candidate=new,
        )


def fallback(archive, directory):
    truth = Scorer(directory).truth
    if archive["model"] != checksum(transitions.FIT_PATH) or archive[
        "base"
    ] != checksum(ROOT / "serving/regional.json"):
        raise ValueError("Benchmark grid uses another model")
    result = {}
    for j, h in enumerate((15, 30, 60)):
        keys = sorted(
            (int(datetime.fromisoformat(t).timestamp()), v)
            for (t, lead), v in truth.items()
            if lead == h
        )
        times, y = map(np.array, zip(*keys, strict=True))
        np.testing.assert_array_equal(times, archive["issue"])
        result[str(h)] = {
            key: score(archive[key][:, j], y, np.ones(len(y)))
            for key in ("current", "candidate")
        }
    np.testing.assert_array_equal(archive["current"][:, 2], archive["candidate"][:, 2])
    return result


def write(name, data):
    (HERE / name).write_text(
        json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )


def run(args):
    with (
        np.load(args.panel / "panel.npz") as panel,
        np.load(args.latest) as extra,
        np.load(args.benchmark) as benchmark,
    ):
        for h in (15, 30):
            build(panel, extra, h)
        result, report = policy()
        diagnostic = {
            "benchmark": fallback(benchmark, args.data),
            "ledger": str(extra["source"]),
            "until": int(extra["until"]),
        }
        replay, _ = decision66.archive()
        matched = np.isfinite(extra["coast"]).all(axis=1)
        aligned = {t for t, _ in replay["issues"]} & set(
            extra["issue"][matched].tolist()
        )
        diagnostic["supplement_overlap"] = len(aligned)
        write("decision.json", report)
        write("results.json", diagnostic)
        print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("panel", "latest", "benchmark", "data"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(parser.parse_args())
