"""Distill chronological all-source forecasts into a radar-and-gauge model."""

import json
from pathlib import Path

import numpy as np
from common import summary
from experiment import assemble, design, fit, predict
from features47 import CORE, Network
from panel import index, minute
from sklearn.ensemble import HistGradientBoostingRegressor

OOF_FOLDS = (
    ("2025-02-01", "2025-03-01"),
    ("2025-03-01", "2025-04-01"),
    ("2025-11-01", "2025-12-01"),
    ("2025-12-01", "2026-01-01"),
)
TEACHER = "all_full"
STUDENT = "radar_network"
TEACHER_WEIGHT = 0.5
MAX_ROWS = 120_000


def student(x, target):
    return HistGradientBoostingRegressor(
        max_leaf_nodes=12,
        max_iter=80,
        learning_rate=0.08,
        l2_regularization=6,
        min_samples_leaf=80,
        early_stopping=False,
        random_state=47,
    ).fit(x, target)


def sample(eligible):
    return np.random.default_rng(4807).choice(
        eligible, min(MAX_ROWS, len(eligible)), replace=False
    )


def chronological_labels(x, names, rows):
    result = np.full(len(rows), np.nan)
    folds = []
    # A gauge label becomes available only after its verifying window ends.
    issue = rows[:, 0]
    verifying_end = issue + (rows[:, 2] + 5) // 5
    for start, stop in OOF_FOLDS:
        lo, hi = index(minute(start)), index(minute(stop))
        validation = (issue >= lo) & (verifying_end < hi)
        past = verifying_end < lo
        if not np.any(validation) or not np.any(past):
            raise ValueError(f"Missing training or prediction data for {start}")
        if np.isfinite(result[validation]).any():
            raise ValueError(f"Overlapping prediction fold at {start}")
        if verifying_end[past].max() >= issue[validation].min():
            raise ValueError(f"Training labels overlap prediction issues at {start}")
        model = fit(x[past], names, rows[past], TEACHER)
        result[validation] = predict(model, x[validation], names, TEACHER)
        folds.append(
            {
                "start": start,
                "stop": stop,
                "teacher_eligible": int(past.sum()),
                "student_eligible": int(validation.sum()),
            }
        )
        print(f"Chronological teacher fold {start} completed", flush=True)
    return result, folds


def main():
    net = Network()
    sites = [net.sites.index(name) for name in CORE]
    x, names, rows = assemble(net, "train", sites, (), "full")
    soft, folds = chronological_labels(x, names, rows)
    y = rows[:, 3]
    paired = sample(np.flatnonzero(np.isfinite(soft)))
    supervised = sample(np.arange(len(y)))
    student_x = design(x, names, STUDENT)
    models = {
        "hard_matched": student(student_x[paired], y[paired]),
        "distilled_matched": student(
            student_x[paired],
            (1 - TEACHER_WEIGHT) * y[paired] + TEACHER_WEIGHT * soft[paired],
        ),
        "hard_all_2025_eligible": student(student_x[supervised], y[supervised]),
    }
    teacher = fit(x, names, rows, TEACHER)
    report = {
        "experiment": 7,
        "teacher_weight": TEACHER_WEIGHT,
        "matched_fit_rows": len(paired),
        "full_fit_rows": len(supervised),
        "full_eligible_rows": len(y),
        "distillation_eligible_rows": int(np.isfinite(soft).sum()),
        "oof_folds": folds,
        "evaluations": {},
    }
    for split in ("test", "spring"):
        report["evaluations"][split] = {}
        for mode in ("full", "hidden"):
            test, fields, held = assemble(net, split, sites, (), mode)
            inputs = design(test, fields, STUDENT)
            predictions = {
                key: np.clip(model.predict(inputs), 0, 1)
                for key, model in models.items()
            }
            predictions["all_source_teacher"] = predict(teacher, test, fields, TEACHER)
            ir_missing = ~np.isfinite(test[:, fields.index("ir_brightness")])
            populations = {
                "all_issues": np.ones(len(held), bool),
                "ir_missing": ir_missing,
            }
            report["evaluations"][split][mode] = {
                population: {
                    key: summary(held[mask], values[mask])
                    for key, values in predictions.items()
                }
                for population, mask in populations.items()
            }
    path = Path(__file__).with_suffix(".json")
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
