"""Fit the regional release and replay it on paired out-of-training issues."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import softmax

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "63-learned-radar"
ROOT = HERE.parents[1]
sys.path.insert(0, str(PREVIOUS))
import rain_study as study
from rain_study import t
from rain_target import OFFSETS

METHODS = {15: "refit", 30: "combined", 60: "tracker"}


def cohorts(issue, h, y, n):
    train, validation, test = [m & (y >= 0) for m in t.replay.splits(issue, h)]
    # July's embargo separates validation from test. Its complete labels can
    # still contribute to a final decision fit after both comparisons.
    eligible = (issue - 25 >= t.replay.midnight(1)) & (y >= 0)
    history = np.arange(len(issue)) < n
    split = np.select(
        [validation, test & history, test & ~history],
        ["validation", "historical", "receipt"],
        default="gap",
    )
    return train, validation, test, eligible, split


def rows(data, tracks, h, frozen=None):
    x, w = data["regional"], data["weights"]
    j = t.LEADS.index(h)
    issue = data["stamps"][: len(x)]
    index = issue + h - data["start"]
    y = t.labels(data["mm"], index)
    train, validation, test, eligible, split = cohorts(issue, h, y, data["n"])
    method = METHODS[h]
    extra = {} if method == "refit" else {method: tracks[method][: len(x)]}
    fitted, coeff = t.models(x, extra, j, y, w, train)
    _, design = t.design(x, j)
    if extra:
        design = np.column_stack([design, extra[method][:, j]])
    if frozen is None:
        beta = coeff[method]
    else:
        beta = frozen["coefficients"][str(h)]
        t.replay.check_refit(design, np.asarray(coeff[method]), np.asarray(beta))
    candidate = softmax(design @ beta, axis=1)
    if frozen is None:
        np.testing.assert_array_equal(candidate, fitted[method])
    grid = t.replay.horizon_models()[h]
    baseline = np.array(
        [t.replay.predict(grid, float(g))["probabilities"] for g in x[:, (j + 1) * 3]]
    )
    archive = {
        "issue": issue[eligible] * 60,
        "weight": w[eligible],
        "target": y[eligible],
        "features": design[eligible],
        "candidate": candidate[eligible],
        "baseline": baseline[eligible],
        "p": 1 - candidate[eligible, 0],
        "baseline_p": 1 - baseline[eligible, 0],
        "split": split[eligible],
        "readings": data["mm"][index[eligible, None] + OFFSETS],
    }
    forecasts = {"grid": baseline, "tracker": candidate}
    locked = t.thresholds(forecasts, y, w, validation)
    results = {}
    for name, use in (
        ("historical", split == "historical"),
        ("receipt", split == "receipt"),
        ("pooled", test),
    ):
        q = t.subset(forecasts, use)
        if name == "historical":
            q["phase43"] = t.replay.base_probs(data["refs"][h][use[: data["n"]]], h)
        summary = t.summarize(
            issue[use], x[use], data["mm"], data["start"], h, q, w[use], locked, "grid"
        )
        results[name] = compact(summary)
    return beta, archive, results


def compact(summary):
    result = {k: summary[k] for k in ("n", "weighted", "classes", "storms", "clusters")}
    result["scores"] = {}
    for model, row in summary["scores"].items():
        item = {k: row[k] for k in ("brier", "rps", "low_during_rain")}
        if model != "phase43":
            item["validation_cutoff"] = row["alerts"]["earlier"]
        if model != "tracker":
            diff = summary["tracker_minus"][model]
            item["candidate_minus_model"] = [diff["mean"], *diff["interval"]]
        result["scores"]["candidate" if model == "tracker" else model] = item
    return result


def export(args, data, tracks):
    prior = json.loads((PREVIOUS / "rain.json").read_bytes())
    t.require_target(prior)
    dual = json.loads((PREVIOUS / "arms.json").read_bytes())["dual"]
    if t.checksum(PREVIOUS / "arms.json") != prior["arms"] or prior["winner"] != "dual":
        raise ValueError("Unregistered model")
    model = {"target_id": t.TARGET, "coefficients": {}, "dual": dual}
    results = {"target_id": t.TARGET, "leads": {}}
    out = ROOT / "serving/regional.json"
    path = HERE / "results.json"
    frozen = None
    if not args.write:
        frozen = json.loads(out.read_bytes())
        t.require_target(frozen)
        if frozen["dual"] != dual:
            raise ValueError("Regional network differs from radar selection")
    archives = {}
    for h, method in METHODS.items():
        beta, archive, reports = rows(data, tracks, h, frozen)
        for name, panel in reports.items():
            old = prior["regional"][str(h)][name]["scores"]
            for k, control in (("candidate", method), ("grid", "grid")):
                for metric in ("brier", "rps"):
                    np.testing.assert_allclose(
                        panel["scores"][k][metric],
                        old[control][metric],
                        atol=1e-8,
                        rtol=0,
                    )
        model["coefficients"][str(h)] = beta
        results["leads"][str(h)] = reports
        archives[h] = archive
    if args.write:
        out.write_text(json.dumps(model, allow_nan=False, indent=2) + "\n")
    results["model_sha256"] = t.checksum(out)
    if args.write:
        path.write_text(json.dumps(results, allow_nan=False, indent=2) + "\n")
    else:
        t.replay.check_result(results, json.loads(path.read_bytes()))
    for h, archive in archives.items():
        np.savez(args.output / f"{h}.npz", **archive)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "input", "output", "evidence", "panel"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument(
        "--write", action="store_true", help="Replace the checked-in fit and evaluation"
    )
    args = parser.parse_args()
    data, tracks, selection = study.verified_inputs(args)
    if selection["primary"] != "dual":
        raise ValueError("Unexpected radar selection")
    export(args, data, tracks)


if __name__ == "__main__":
    main()
