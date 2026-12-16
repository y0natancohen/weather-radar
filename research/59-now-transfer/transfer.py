"""Test whether projected and present echo properties improve the fixed Coast forecast."""

import argparse
import csv
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "coast-benchmark"))
from score import LEADS, VERSION, Benchmark, Scorer, brier, read_values

PENALTY = 8.0
PRIMARY = "joint_contrasts"
SPLIT = int(datetime(2025, 11, 1, tzinfo=UTC).timestamp() // 60)


def features(fields, base):
    coverage, rank, persistence = fields.transpose(2, 0, 1)
    raw = np.stack((np.sqrt(coverage), rank / 5, persistence), axis=-1)
    contrasts = np.stack((rank / 5 - coverage, persistence - coverage), axis=-1)
    lead = np.asarray(LEADS)[:, None]
    decay = 15 / lead
    now_decay = 0.5 ** (lead / 15)
    future = contrasts[:, 1:] * decay
    now = contrasts[:, :1] * now_decay
    joint = np.concatenate((future, now), axis=-1)
    return {
        "calibration": np.stack(
            (np.ones_like(base), logit(np.clip(base, 1e-5, 1 - 1e-5)) / 4), axis=-1
        ),
        "coverage": raw[:, 1:, :1] * decay,
        "rank": future[:, :, :1],
        "persistence": future[:, :, 1:],
        "projected_contrasts": future,
        "now_contrasts": now,
        PRIMARY: joint,
        "no_decay": np.concatenate(
            (contrasts[:, 1:], np.repeat(contrasts[:, :1], len(LEADS), axis=1)), axis=-1
        ),
        "raw_triplets": np.concatenate(
            (raw[:, 1:] * decay, raw[:, :1] * now_decay), axis=-1
        ),
        "only_15": joint * (lead == 15),
    }


def fit(x, base, truth, *, penalty=PENALTY):
    offsets = logit(np.clip(base, 1e-5, 1 - 1e-5)).ravel()
    design = x.reshape(len(offsets), -1)
    y = truth.ravel()

    def objective(weights):
        logits = offsets + design @ weights
        loss = np.sum(np.logaddexp(0, logits) - logits * y)
        gradient = design.T @ (expit(logits) - y)
        return loss + penalty * (weights @ weights) / 2, gradient + penalty * weights

    result = minimize(objective, np.zeros(design.shape[1]), method="L-BFGS-B", jac=True)
    if not result.success:
        raise ValueError(result.message)
    return result.x


def predict(x, base, weights):
    # Exact zero and one stay fixed under finite changes in log odds.
    multiplier = np.exp(x @ weights)
    return base * multiplier / (1 - base + base * multiplier)


def interventions(x, fields):
    for name, columns in (
        ("remove_rank", [0, 2]),
        ("remove_persistence", [1, 3]),
        ("remove_projected", [0, 1]),
        ("remove_now", [2, 3]),
    ):
        modified = x.copy()
        modified[:, :, columns] = 0
        yield name, modified
    positive = x.copy()
    positive[:, :, [0, 2]] = np.maximum(0, positive[:, :, [0, 2]])
    yield "positive_rank", positive
    strong = x.copy()
    strong[:, :, 0] *= fields[:, 1:, 1] >= 5
    strong[:, :, 2] *= fields[:, :1, 1] >= 5
    yield "strong_rank", strong


def calibration_slices(fields, base, truth):
    coverage, rank, _ = fields[:, 1:].transpose(2, 0, 1)
    return {
        name: {
            "rows": int(mask.sum()),
            "mean_probability": float(base[mask].mean()),
            "wet_frequency": float(truth[mask].mean()),
        }
        for name, mask in (
            ("all", np.ones_like(base, dtype=bool)),
            ("zero_coverage", coverage == 0),
            ("strong", rank >= 5),
            ("low_rank_contrast", rank / 5 - coverage < -0.20),
        )
        if mask.any()
    }


def summarize(issues, y, base, pred):
    squared = (y - pred) ** 2
    change = squared - (y - base) ** 2
    days, indices = np.unique(issues // 1440, return_inverse=True)
    totals = np.bincount(indices, weights=change.mean(axis=1))
    counts = np.bincount(indices)
    draws = np.random.default_rng(59).integers(len(days), size=(5000, len(days)))
    deltas = totals[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return {
        "brier": float(squared.mean()),
        "by_lead": squared.mean(axis=0).tolist(),
        "wet_brier": float(squared[y == 1].mean()),
        "dry_brier": float(squared[y == 0].mean()),
        "dry_mean_probability": float(pred[y == 0].mean()),
        "dry_false_alarms_above_half": int(np.sum((pred > 0.5) & (y == 0))),
        "detected_above_half": int(np.sum((pred > 0.5) & (y == 1))),
        "paired_day_delta_95": np.quantile(deltas, [0.025, 0.975]).tolist(),
        "days_improved": int((totals < 0).sum()),
        "leave_one_date_out_delta_range": [
            float(fn((totals.sum() - totals) / (counts.sum() - counts)))
            for fn in (min, max)
        ],
    }


def timestamps(issues):
    return [
        datetime.fromtimestamp(int(t) * 60, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        for t in issues
    ]


def verified_matrix(rows, stamps):
    if len(stamps) != len(set(stamps)) or len(rows) != len(stamps) * len(LEADS):
        raise ValueError("Incomplete or duplicate panel")
    return np.array([[rows[t, h] for h in LEADS] for t in stamps])


def run(dataset, panel, predictions):
    benchmark = Benchmark(dataset)
    with np.load(panel) as data:
        issues = data["issue"]
        base = data["p51"]
        train = data["split"] == "train"
        test = data["split"] == "eval"
        if not np.all(train | test) or max(issues[train]) >= min(issues[test]):
            raise ValueError("Invalid train/eval split")
        fields = data["fields"]
        if not np.isfinite(fields).all() or not np.all((base >= 0) & (base <= 1)):
            raise ValueError("Non-finite radar input or invalid incumbent")
        x = features(fields, base)
    train_rows = read_values(benchmark.verified("train.csv.gz"), "rain")
    y = verified_matrix(train_rows, timestamps(issues[train]))
    validation = issues[train] >= SPLIT
    before = issues[train] + 62 < SPLIT
    base_train = base[train]
    models = {}
    for name, matrix in x.items():
        design = matrix[train]
        weights = fit(design[before], base_train[before], y[before])
        pred = predict(design[validation], base_train[validation], weights)
        models[name] = {
            "validation_brier": float(np.mean((pred - y[validation]) ** 2)),
            "weights": fit(design, base_train, y).tolist(),
        }

    stamps = timestamps(issues[test])
    scorer = Scorer(dataset)
    truth = verified_matrix(scorer.truth, stamps)
    incumbent = read_values(benchmark.verified("incumbent.csv.gz"), "p_rain")
    reference = verified_matrix(incumbent, stamps)
    np.testing.assert_allclose(reference, base[test], atol=1e-12, rtol=0)
    for name, matrix in x.items():
        pred = predict(matrix[test], reference, np.asarray(models[name]["weights"]))
        keyed = {
            (t, h): p
            for t, row in zip(stamps, pred, strict=True)
            for h, p in zip(LEADS, row, strict=True)
        }
        if not np.all((pred >= 0) & (pred <= 1)):
            raise ValueError("Invalid corrected probability")
        models[name].update(summarize(issues[test], truth, reference, pred))
        verified_score = brier(scorer.truth, keyed)
        np.testing.assert_allclose(
            verified_score, models[name]["brier"], atol=1e-12, rtol=0
        )
        if name == PRIMARY:
            with predictions.open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["issue_utc", "lead_min", "p_rain"])
                writer.writerows((*key, p) for key, p in keyed.items())
            score, verdict = scorer.result(predictions)
            np.testing.assert_allclose(score, models[name]["brier"], atol=1e-12, rtol=0)
            models[name]["verdict"] = verdict

    weights = np.asarray(models[PRIMARY]["weights"])
    diagnostics = {
        name: summarize(
            issues[test], truth, reference, predict(matrix, reference, weights)
        )
        for name, matrix in interventions(x[PRIMARY][test], fields[test])
    }
    return {
        "version": VERSION,
        "target_id": benchmark.manifest["target_id"],
        "train_rows": int(y.size),
        "validation_rows": int(y[validation].size),
        "validation_wet": int(y[validation].sum()),
        "validation_incumbent": float(
            np.mean((base_train[validation] - y[validation]) ** 2)
        ),
        "eval_rows": int(truth.size),
        "eval_wet": int(truth.sum()),
        "eval_dates": len(set(issues[test] // 1440)),
        "incumbent": summarize(issues[test], truth, reference, reference),
        "primary": PRIMARY,
        "models": models,
        "post_hoc_interventions": diagnostics,
        "train_calibration": calibration_slices(fields[train], base_train, y),
        "eval_calibration": calibration_slices(fields[test], reference, truth),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--panel", required=True, type=Path)
    parser.add_argument("--predictions", required=True, type=Path)
    args = parser.parse_args()
    result = run(args.dataset, args.panel, args.predictions)
    print(json.dumps(result, indent=2, allow_nan=False))
