"""Check whether neighboring projections correct the frozen Phase 51 probabilities."""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "coast-benchmark"), str(HERE.parents[1] / "serving")]
from nowcast import predict as radar_probability
from score import LEADS, TARGET, VERSION, Benchmark, Scorer, read_values
from transfer import SPLIT, fit, predict, summarize, timestamps, verified_matrix

CENTER = 12
PRIMARY = "displacement"


def spatial_difference(values):
    axis = np.arange(-CENTER, CENTER + 1)
    distance_squared = axis[:, None] ** 2 + axis[None, :] ** 2
    sigma = (np.array(LEADS) + 10) / 10
    kernel = np.exp(-distance_squared / (2 * sigma[:, None, None] ** 2))
    kernel /= kernel.sum(axis=(1, 2), keepdims=True)
    # Subtraction before averaging keeps flat patches exactly neutral.
    diff = values - values[:, :, CENTER, CENTER, None, None]
    return np.einsum("nhyx,hyx->nh", diff, kernel)


def timing(probability, velocity):
    # Sampling one step upstream represents an echo arriving five minutes later.
    index, lead = np.indices(probability.shape[:2])
    center = probability[:, :, CENTER, CENTER]
    vx, vy = velocity.transpose(2, 0, 1)
    inside = np.maximum(abs(vx), abs(vy)) <= CENTER

    def shift(sign):
        positions = [index, lead, CENTER + sign * vy, CENTER + sign * vx]
        sampled = map_coordinates(probability, positions, order=1)
        return np.where(inside, sampled, center)

    later, earlier = shift(-1), shift(1)
    return (later + earlier) / 2 - center, (later - earlier) / 2, inside


def signals(patches, velocity):
    coverage, rank, persistence = np.moveaxis(patches[:, 1:], 2, 0)
    wet = radar_probability(coverage, rank, persistence)[0]
    blur = spatial_difference(wet)
    zero = np.zeros_like(coverage)
    speed, direction, inside = timing(wet, velocity[:, 1:])
    variants = {
        PRIMARY: [blur],
        "coverage": [spatial_difference(coverage)],
        "without_rank": [
            spatial_difference(radar_probability(coverage, zero, persistence)[0])
        ],
        "without_persistence": [
            spatial_difference(radar_probability(coverage, rank, zero)[0])
        ],
        "time_average": [speed],
        "time_shift": [direction],
        "joint": [blur, speed, direction],
    }
    return (
        {k: np.stack(v, axis=-1) for k, v in variants.items()},
        wet[:, :, CENTER, CENTER],
        inside,
    )


def report_examples(stamps, truth, base, corrected, center, delta):
    gain = (base - truth) ** 2 - (corrected - truth) ** 2
    examples = []
    for j, lead in enumerate(LEADS):
        for i in (gain[:, j].argmax(), gain[:, j].argmin()):
            examples.append(
                {
                    "issue_utc": stamps[i],
                    "lead": lead,
                    "wet": int(truth[i, j]),
                    "center": float(center[i, j]),
                    "displacement_delta": float(delta[i, j]),
                    "phase51": float(base[i, j]),
                    "corrected": float(corrected[i, j]),
                }
            )
    return examples


def run(directory, panel, candidate):
    benchmark = Benchmark(directory)
    with np.load(panel) as data:
        issue = data["issue"]
        split = data["split"]
        baseline = data["p51"]
        patches = data["patches"]
        np.testing.assert_allclose(data["fields"], patches[:, :, :, CENTER, CENTER])
        designs, center, inside = signals(patches, data["velocity"])
    train, test = split == "train", split == "eval"
    if not np.all(train | test) or issue[train].max() >= issue[test].min():
        raise ValueError("Invalid chronological split")
    labels = read_values(benchmark.verified("train.csv.gz"), "rain")
    y_train = verified_matrix(labels, timestamps(issue[train]))
    base_train = baseline[train]
    scorer = Scorer(directory)
    stamps = timestamps(issue[test])
    y = verified_matrix(scorer.truth, stamps)
    locked = read_values(benchmark.verified("incumbent.csv.gz"), "p_rain")
    p = verified_matrix(locked, stamps)
    np.testing.assert_allclose(p, baseline[test], atol=1e-12, rtol=0)
    early = issue[train] + 62 < SPLIT
    late = issue[train] >= SPLIT
    primary_signal = designs.pop(PRIMARY)
    # Score the registered rule last to keep its CSV as the reproducible artifact.
    designs.update(fixed_unit=primary_signal, displacement=primary_signal)
    arms = {"phase51": summarize(issue[test], y, p, p)}
    for name, x in designs.items():
        if name == "fixed_unit":
            weights = np.ones(1)
        else:
            weights = fit(x[train], base_train, y_train, penalty=1)
        adjusted = predict(x[test], p, weights)
        with candidate.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["issue_utc", "lead_min", "p_rain"])
            for t, row in zip(stamps, adjusted, strict=True):
                writer.writerows((t, h, v) for h, v in zip(LEADS, row, strict=True))
        value, verdict = scorer.result(candidate)
        stats = summarize(issue[test], y, p, adjusted)
        np.testing.assert_allclose(value, stats["brier"], rtol=0, atol=1e-12)
        arms[name] = {"coefficients": weights.tolist(), "verdict": verdict, **stats}
        if name in (PRIMARY, "coverage"):
            arms[name]["coefficient_stability"] = {
                period: float(
                    fit(x[train][mask], base_train[mask], y_train[mask], penalty=1)[0]
                )
                for period, mask in (("early", early), ("late", late))
            }
        if name == PRIMARY:
            examples = report_examples(
                stamps, y, p, adjusted, center[test], x[test, :, 0]
            )

    return {
        "version": VERSION,
        "target_id": TARGET,
        "verdict": arms[PRIMARY]["verdict"],
        "leads": list(LEADS),
        "eval_rows": y.size,
        "wet_rows": int(y.sum()),
        "timing_outside_patch": int((~inside[test]).sum()),
        "arms": arms,
        "largest_gain_and_loss_per_lead": examples,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("panel", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    results = run(args.dataset, args.panel, args.candidate)
    (HERE / "motion.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )
    print(results["verdict"])
