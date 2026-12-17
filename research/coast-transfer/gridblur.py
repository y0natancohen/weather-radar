"""Compare spatially averaged grid probabilities with the Coast forecast."""

import argparse
import csv
import gzip
import json
from datetime import datetime
from pathlib import Path

import numpy as np
from motion import CENTER, signals, spatial_difference
from panel59 import ROOT, probabilities
from transfer import predict, summarize, timestamps, verified_matrix

HERE = Path(__file__).resolve().parent
from rain_target import TARGET, observed
from score import LEADS, VERSION, Benchmark, Scorer, brier, read_values


def issue_truth(issues):
    start, end = issues.min() - 2, issues.max() + 2
    readings = {}
    with gzip.open(ROOT / "research/32-maximum/gauge.csv.gz", "rt") as f:
        for row in csv.DictReader(f):
            t = int(datetime.fromisoformat(row["target"]).timestamp() // 60)
            if start <= t <= end:
                readings[t] = float(row["mm"])
    labels = [observed(readings, t) for t in issues]
    if None in labels:
        raise ValueError("Incomplete five-minute Now label")
    return (np.array(labels)[:, None] > 0).astype(float)


def smooth(patches, centers):
    axis = np.arange(-CENTER, CENTER + 1)
    kernel = np.exp(-0.5 * (axis[:, None] ** 2 + axis[None, :] ** 2))
    kernel /= kernel.sum()
    out = np.empty_like(centers)
    for start in range(0, len(patches), 32):
        idx = slice(start, start + 32)
        pixels = patches[idx].transpose(0, 3, 4, 1, 2).reshape(-1, 4, 3).astype(float)
        forecast = probabilities(pixels)
        grid = np.column_stack((forecast["p57"], forecast["p58"])).T.reshape(
            4, -1, len(axis), len(axis)
        )
        np.testing.assert_allclose(
            centers[idx], grid[:, :, CENTER, CENTER].T, atol=1e-12, rtol=0
        )
        out[idx, 0] = np.einsum("nyx,yx->n", grid[0], kernel)
        out[idx, 1:] = centers[idx, 1:] + spatial_difference(grid[1:].swapaxes(0, 1))
    return out


def radar_weight(grid, base, truth):
    delta = grid - base
    denominator = np.sum(delta**2)
    if not denominator:
        raise ValueError("Radar and incumbent identical on all training rows")
    return float(np.clip(np.sum(delta * (truth - base)) / denominator, 0, 1))


def run(dataset, panel, predictions):
    benchmark = Benchmark(dataset)
    with np.load(panel) as data:
        issues = data["issue"]
        train, test = data["split"] == "train", data["split"] == "eval"
        if not np.all(train | test) or max(issues[train]) + 62 >= min(issues[test]):
            raise ValueError("Invalid training split")
        base = data["p51"]
        point = np.column_stack((data["p57"], data["p58"]))
        patches = data["patches"]
        average = smooth(patches, point)
        x = signals(patches[test], data["velocity"][test])[0]["displacement"]
        unit = predict(x, base[test], np.ones(1))
    training_rows = read_values(benchmark.verified("train.csv.gz"), "rain")
    y = verified_matrix(training_rows, timestamps(issues[train]))
    arms = {}
    for name, p in (("center", point), ("average", average)):
        weight = radar_weight(p[train, 1:], base[train], y)
        for variant, w in (("direct", 1), ("half", 0.5), ("fit", weight)):
            arms[f"{name}_{variant}"] = w, w * p[test, 1:] + (1 - w) * base[test]

    arms["center_quarter"] = 0.25, 0.25 * point[test, 1:] + 0.75 * base[test]
    arms["average_quarter"] = 0.25, 0.25 * average[test, 1:] + 0.75 * base[test]
    for name, later in (("phase51", base[test]), ("unit", unit)):
        arms["half15_" + name] = (
            [0.5, 0, 0],
            np.column_stack([arms["average_half"][1][:, 0], later[:, 1:]]),
        )

    arms["quarter15_unit"] = (
        [0.25, 0, 0],
        np.column_stack([arms["average_quarter"][1][:, 0], unit[:, 1:]]),
    )
    dates = issues[test]
    now = issue_truth(dates)
    stamps = timestamps(dates)
    scorer = Scorer(dataset)
    truth = verified_matrix(scorer.truth, stamps)
    reference = verified_matrix(
        read_values(benchmark.verified("incumbent.csv.gz"), "p_rain"), stamps
    )
    np.testing.assert_allclose(reference, base[test], rtol=0, atol=1e-12)
    results = {
        "version": VERSION,
        "target_id": TARGET,
        "leads": LEADS,
        "issues": len(dates),
        "wet_now": int(now.sum()),
        "wet_future": int(truth.sum()),
        "now": {
            name: summarize(dates, now, point[test, :1], p[test, :1])
            for name, p in (("center", point), ("average", average))
        },
        "future": {"phase51": summarize(dates, truth, reference, reference)},
    }
    for name, (weight, p) in arms.items():
        keyed = {
            (t, h): v
            for t, row in zip(stamps, p, strict=True)
            for h, v in zip(LEADS, row, strict=True)
        }
        stats = summarize(dates, truth, reference, p)
        np.testing.assert_allclose(
            brier(scorer.truth, keyed), stats["brier"], rtol=0, atol=1e-12
        )
        if name == "quarter15_unit":
            with predictions.open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["issue_utc", "lead_min", "p_rain"])
                writer.writerows((*key, value) for key, value in keyed.items())
            value, verdict = scorer.result(predictions)
            np.testing.assert_allclose(value, stats["brier"], atol=1e-12, rtol=0)
            stats["verdict"] = verdict
        results["future"][name] = {"radar_weight": weight, **stats}
    results["fifteen"] = {
        name: summarize(dates, truth[:, :1], reference[:, :1], p[:, :1])
        for name, p in (
            ("phase51", reference),
            ("average_quarter", arms["average_quarter"][1]),
            ("average_half", arms["average_half"][1]),
        )
    }
    results["average_vs_center"] = summarize(
        dates, truth, point[test, 1:], average[test, 1:]
    )
    candidate = arms["average_quarter"][1][:, 0]
    delta = (candidate - truth[:, 0]) ** 2 - (reference[:, 0] - truth[:, 0]) ** 2
    results["quarter15_largest_gain_and_loss"] = [
        {
            "issue": stamps[i],
            "wet": int(truth[i, 0]),
            "phase51": float(reference[i, 0]),
            "center": float(point[test, 1][i]),
            "average": float(average[test, 1][i]),
            "blend": float(candidate[i]),
        }
        for i in (delta.argmin(), delta.argmax())
    ]
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("panel", type=Path)
    parser.add_argument("predictions", type=Path)
    args = parser.parse_args()
    results = run(args.dataset, args.panel, args.predictions)
    (HERE / "gridblur.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )
