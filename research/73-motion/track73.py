"""Produce the matched comparisons and record one local experiment."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import mlflow
import numpy as np
import rain73 as rain
from combine73 import RULES
from evaluate73 import HERE, write
from prefect import flow, task


@task(persist_result=False, cache_policy=None)
def effects(root):
    with (root / "scores.csv").open() as stream:
        scores = {
            (a["cohort"], a["lead"], a["method"]): float(a["brier"])
            for a in csv.DictReader(stream)
        }
    factorial = {v: k for k, v in rain.FACTORIAL.items()}
    pairs = {}
    for label, i, x, y in [
        ("pure_flow", 0, False, True),
        ("warp", 1, False, True),
        ("frozen", 2, "none", "frozen"),
        ("dense", 2, "none", "dense"),
        ("retrain", 2, "frozen", "dense"),
    ]:
        pairs[label] = [
            (a, factorial[(*f[:i], y, *f[i + 1 :])])
            for f, a in factorial.items()
            if f[i] == x
        ]
    pairs.update(
        combined=[("matched72", "champ_flow")],
        moving_vs_stationary=[("stationary", "champ_warped")],
        rank_vs_mask_warp=[("champ_warped", "rankwarp")],
    )
    rows = []
    for cohort, lead in sorted({(c, l) for c, l, _ in scores}):
        for effect, arms in pairs.items():
            for rule in ["all", *RULES]:
                diffs = [
                    scores[cohort, lead, b + "." + r]
                    - scores[cohort, lead, a + "." + r]
                    for a, b in arms
                    for r in RULES
                    if rule in ("all", r)
                ]
                rows.append(
                    {
                        "cohort": cohort,
                        "lead": lead,
                        "effect": effect,
                        "rule": rule,
                        "pairs": len(diffs),
                        "improved": int((np.array(diffs) < 0).sum()),
                        "mean_delta": np.mean(diffs),
                        "best": min(diffs),
                        "worst": max(diffs),
                    }
                )
    with (root / "effects.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return {m: v for (c, l, m), v in scores.items() if c == "regional" and l == "mean"}


@flow(name="rain-motion-comparison", persist_result=False)
def record(root):
    root = root.resolve()
    mlflow.set_tracking_uri((root / "mlruns").as_uri())
    mlflow.set_experiment("rain-motion-73")
    with mlflow.start_run(run_name="paired-evaluation"):
        metrics = effects(root)
        selection = json.loads((root / "selection.json").read_text())
        mlflow.log_params(
            {
                "selected": selection["selected"],
                "strategies": len(metrics),
                "train": 4504,
                "validation": 2721,
                "replay": 3470,
                "draws": 5000,
            }
        )
        mlflow.log_metrics(metrics)
        outputs = [
            "scores.csv.gz",
            "coverage.json",
            "effects.csv",
            "selection.json",
            "history.csv",
            "history.json",
        ]
        files = [
            root / k
            for k in [
                *outputs,
                "fields.npz",
                "dual.npz",
                "dual-fit.npz",
                "grid.parquet",
                "matched.parquet",
                *(k + ".npz" for k in rain.ARMS),
            ]
        ]
        source = [
            *HERE.glob("*.py"),
            HERE / "PLAN.md",
            HERE / "report.html",
            HERE / "echo.json",
            rain.PREV / "regional-manifest.json",
            rain.PREV / "metrics72.py",
            rain.PREV / "models72.py",
            rain.PREV / "spatial72.py",
        ]
        write(
            root / "manifest.json",
            {
                "sha256": {a.name: rain.digest(a) for a in files},
                "source": {
                    str(a.relative_to(HERE.parent)): rain.digest(a)
                    for a in sorted(source)
                },
            },
        )
        for name in [*outputs, "manifest.json"]:
            mlflow.log_artifact(str(root / name))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    record(parser.parse_args().root)
