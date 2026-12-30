"""Freeze hour inputs and score the two radar substitutions on paired Coast windows."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from decision70 import (
    HERE,
    comparison,
    csv_bytes,
    evidence,
    extended,
    mix,
    study,
    transitions,
)
from decision70 import latest as parse_latest
from binary_replay import prepare
from rain_target import observed
from score import Scorer, checksum


def features(panel, kind):
    name = "predictions" if kind == "panel" else "coast"
    with (
        np.load(panel / f"{kind}.npz") as v,
        np.load(panel / f"neural/{name}.npz") as pred,
    ):
        np.testing.assert_array_equal(v["issue"], pred["issue"])
        use = (
            (v["validation"][:, 2] | v["test"][:, 2]) if kind == "panel" else v["test"]
        )
        raw = v["x"][use]
        if kind == "coast":
            # Recover exact 3×3 means from the float32 point archive.
            raw[:, 12:14] = np.rint(raw[:, 12:14] * 9) / 9
        x = transitions.neural_features(raw, v["tracks"][use])[:, 2]
        return (
            v["issue"][use] * 60,
            x,
            pred["nn_dual"][use, 2],
            v["current"][use],
            v["labels"][use, 1:],
        )


def freeze(panel, scorer, benchmark, recent):
    issue, x, p, current, y = features(panel, "panel")
    served = transitions.neural_probability(x)
    np.testing.assert_allclose(served, p, rtol=0, atol=1e-12)
    p = served
    prior, actual = evidence()
    np.testing.assert_array_equal(prior["issue"], issue)
    np.testing.assert_array_equal(prior["p"], current[:, 2])
    np.testing.assert_array_equal(actual, y[:, 2])
    times, features60, forecast, base, y = features(panel, "coast")
    if (y < 0).any():
        raise ValueError("Missing benchmark labels")
    # Match v4's full-grid precision. The older point replay can shift the last few bits.
    with np.load(benchmark) as grid:
        np.testing.assert_array_equal(times, grid["issue"])
        exact = grid["current"]
        np.testing.assert_allclose(base, exact, rtol=0, atol=1e-8)
        np.testing.assert_allclose(
            grid["candidate"][:, 2], exact[:, 2], rtol=0, atol=1e-12
        )
        np.testing.assert_allclose(grid["neural60"], forecast, rtol=0, atol=1e-7)
        forecast = grid["neural60"]
        if str(grid["model"]) != checksum(transitions.FIT_PATH) or str(
            grid["base"]
        ) != checksum(HERE.parents[1] / "serving/regional.json"):
            raise ValueError("Unexpected serving parameters")
    truth = np.asarray([value for _, value in sorted(scorer.truth.items())]).reshape(
        -1, 3
    )
    np.testing.assert_array_equal(truth, y > 0)
    with np.load(recent) as archive:
        more = {
            "new_" + k: archive[k]
            for k in (
                "issue",
                "current",
                "features60",
                "neural60",
                "shares",
                "readings",
                "coast",
                "source",
                "until",
            )
        }
    np.savez_compressed(
        HERE / "lead60.npz",
        issue=issue,
        x=x,
        p=p,
        times=times,
        features=features60,
        forecast=forecast,
        base=exact,
        truth=truth,
        **more,
    )


def diagnostics(panel, arms):
    common, times, station, _, (base, shares), y, nn = panel
    gauge = dict(common["minutes"])
    now = np.array(
        [
            -1 if (c := observed(gauge, t, unit=60)) is None else c
            for t in times.tolist()
        ]
    )
    wet = y > 0
    split = common["holdout_start"]
    hold = times >= split
    original = np.arange(len(times)) < 569
    regimes = {
        "original": original,
        "original_holdout": original & hold,
        "additional": ~original,
        "all": np.ones_like(wet),
        "holdout": hold,
        "onset": (now == 0) & wet,
        "continuing": (now > 0) & wet,
        "clearing": (now > 0) & ~wet,
        "dry": (now == 0) & ~wet,
    }
    results = {}
    baseline = (mix(station[:, 2], base, arms["v4"]["weight"]) - wet) ** 2
    for name, arm in arms.items():
        weight = arm["weight"]
        r = base if name == "v4" else nn
        c = station[:, 2]
        masses = (1 - weight) * c[:, None] * study.horizon_models()[60][1] + weight * r[
            :, None
        ] * shares
        prob = mix(c, r, weight)
        dist = np.column_stack([1 - prob, masses])
        np.testing.assert_allclose(dist.sum(axis=1), 1, rtol=0, atol=1e-12)
        cdf = dist.cumsum(axis=1)[:, :4]
        rps = ((cdf - (y[:, None] <= np.arange(4))) ** 2).mean(axis=1)
        loss = (prob - wet) ** 2
        delta = loss - baseline
        slices = {}
        for key, m in regimes.items():
            slices[key] = {
                "n": int(m.sum()),
                "wet": int(wet[m].sum()),
                "brier": float(loss[m].mean()),
                "rps": float(rps[m].mean()),
                "delta": float(delta[m].mean()),
            }
        days = times // 86400
        slices["omit_day_delta"] = [
            float(delta[days != day].mean()) for day in np.unique(days)
        ]
        slices["day_interval"] = study.interval(times, delta)
        results[name] = slices
    return results


def write(path, data):
    path.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")


def run(panel, data, output, benchmark, latest):
    scorer = Scorer(data)
    freeze(panel, scorer, benchmark, latest)
    result, candidates, pairs = comparison(HERE / "lead60.npz")
    selected = result["selected"]
    output.mkdir(parents=True, exist_ok=True)
    for name, (_, predictions) in candidates.items():
        if name == "v4":
            continue
        directory = output if name == selected else output / name
        directory.mkdir(exist_ok=True)
        csv = directory / "predictions.csv"
        csv.write_bytes(csv_bytes(predictions))
        archive = directory / "receipt.json.gz"
        with gzip.GzipFile(archive, "wb", mtime=0) as stream:
            stream.write(json.dumps(pairs[name][1], allow_nan=False).encode())
        report = prepare(data, archive, csv)
        if (
            report["status"] != "pending_approval"
            or report["candidate_brier"] != result["arms"][name]["mean_brier"]
            or report["decisions"]["leads"]["60"] != result["arms"][name]["signal"]
        ):
            raise ValueError("Official promotion mismatch")
    with np.load(HERE / "lead60.npz") as saved:
        receipt_scores = diagnostics(extended(saved, parse_latest(saved)), result["arms"])
    write(HERE / "results.json", receipt_scores)
    write(HERE / "decision.json", result)
    print(selected, result["arms"][selected])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("panel", "data", "output", "benchmark", "latest"):
        parser.add_argument("--" + key, required=True, type=Path)
    run(**vars(parser.parse_args()))
