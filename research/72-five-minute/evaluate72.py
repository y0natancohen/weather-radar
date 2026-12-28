"""Run the predeclared comparison, retaining per-issue predictions for audit."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import mlflow
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from issued72 import issued
from metrics72 import rolling, score
from models72 import HERE, LEAD, Panel, cutoff, strategies
from prefect import flow, task
from rain_target import TARGET


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def write_predictions(path, d, predictions):
    n = len(LEAD)
    cols = {
        k: np.repeat(getattr(d, k), n)
        for k in ("issue", "group", "receipt", "weight", "split")
    }
    cols.update(
        lead=np.tile(LEAD, len(d.issue)),
        label=d.y.ravel(),
        now_class=np.repeat(d.label[:, 0], n),
    )
    cols.update({k: p.ravel() for k, p in predictions.items()})
    pq.write_table(pa.table(cols), path, compression="zstd")


def record(output, name, d, p, mass, cuts, mask, inference):
    selected = d.subset(mask)
    keep = {k: v[mask] for k, v in p.items()}
    info, scores = score(
        selected, keep, {k: v[mask] for k, v in mass.items()}, cuts, inference
    )
    if name == "regional":
        info["rolling"] = rolling(selected, keep)
    output["cohorts"][name] = info
    output["scores"].extend(dict(cohort=name, **row) for row in scores)


@task(persist_result=False, cache_policy=None)
def compare(root, name):
    output = {"cohorts": {}, "scores": []}
    panel = Panel.load(root / (name + ".npz"))
    cal = panel.subset(panel.split == 1)
    if cal.issue[-1] + 62 * 60 >= panel.issue[panel.split == 2][0] - 25 * 60:
        raise ValueError("Calibration and test windows overlap")
    regional = name == "regional"
    d, p, mass, config = strategies(
        panel, cal, root / "spatial.npz" if regional else None
    )
    valid = d.split == 1
    cuts = {key: cutoff(cal, pred[valid]) for key, pred in p.items()}
    output["fit"] = dict(
        config,
        cuts=cuts,
        train=int((panel.split == 0).sum()),
        calibration=len(cal.issue),
    )
    record(output, name + "_development", d, p, mass, cuts, valid, False)
    record(output, name, d, p, mass, cuts, ~valid, True)
    write_predictions(root / (name + ".parquet"), d, p)
    if regional:
        for source, use in (
            ("receipt", d.receipt),
            ("historical", ~d.receipt),
            ("complete", (d.y >= 0).all(1)),
        ):
            record(output, source, d, p, mass, cuts, ~valid & use, True)
    else:
        info, archive = issued(root / "issued.gz")
        output["archive"] = info
        for key, data in archive.items():
            if data.issue.min() <= d.issue.max() + 62 * 60:
                raise ValueError("Overlapping issued archive")
            subset, forecasts, masses, _ = strategies(data, cal)
            record(
                output, key, subset, forecasts, masses, cuts, subset.split == 2, False
            )
            write_predictions(root / (key + ".parquet"), subset, forecasts)
    write_json(root / (name + ".json"), output)


@flow(name="rain-five-minute", persist_result=False, log_prints=True)
def run(root, names):
    root = root.resolve()
    mlflow.set_tracking_uri((root / "mlruns").as_uri())
    mlflow.set_experiment("five-minute-probabilities")
    version = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=HERE, text=True
    ).strip()
    sources = [
        *sorted(HERE.glob("*.py")),
        HERE / "PROTOCOL.md",
        HERE.parent.parent / "serving/champion.json",
    ]
    for name in names:
        inputs = [root / (name + ".npz")]
        if name == "regional":
            inputs += [root / "spatial.npz", root / "trajectories.npz"]
        else:
            inputs.append(root / "issued.gz")
        manifest = {
            "version": version,
            "target": TARGET,
            "leads": LEAD.tolist(),
            "sha256": {path.name: digest(path) for path in sources + inputs},
        }
        with mlflow.start_run(run_name=name):
            mlflow.log_params(
                {
                    "version": version,
                    "model": "tel_aviv_unified_v6",
                    "target": TARGET,
                    "panel": manifest["sha256"][inputs[0].name],
                }
            )
            mlflow.log_dict(manifest, "manifest.json")
            compare(root, name)
            result = root / (name + ".json")
            data = json.loads(result.read_text())
            write_json(root / (name + "-manifest.json"), manifest)
            mlflow.log_artifact(str(result))
            for cohort in data["cohorts"]:
                mlflow.log_metrics(
                    {
                        cohort + "/" + r["method"] + "/" + r["lead"] + "/brier": r[
                            "brier"
                        ]
                        for r in data["scores"]
                        if r["cohort"] == cohort
                    }
                )
            print(name, data["fit"])
            print(
                {
                    r["method"]: r["brier"]
                    for r in data["scores"]
                    if r["cohort"] == name and r["lead"] == "mean"
                }
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("names", nargs="+", choices=["regional", "coast"])
    args = parser.parse_args()
    run(args.root, args.names)
