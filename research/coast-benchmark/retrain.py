"""Fit the Coast model family on benchmark train rows and score frozen predictions."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from build import write_rows
from retrain_data import RESEARCH, add_training_targets, panel
from retrain_models import (
    blend_panel,
    blends,
    fit47,
    fit51,
    fit_experts,
    fit_reference,
    fit_teacher,
    forecast51,
    predict47,
    predict_experts,
    reference,
    teacher_predictions,
)
from score import DEFAULT_DATA, brier, checksum, compare, read_values
from threadpoolctl import threadpool_limits


def train(p):
    n = len(p["y"])
    teacher = np.full_like(p["station_y"], np.nan)
    oof = {k: np.full(n, np.nan) for k in ("reference", "phase47", "learned")}
    experts = {k: np.full(n, np.nan) for group in blends.ROLES.values() for k in group}
    history = []
    for month in [*sorted(set(p["months"])), "final"]:
        final = month == "final"
        mask = np.ones(n, bool) if final else p["months"] == month
        cutoff = None if final else p["t"][mask].min() - 1440
        past = np.ones(n, bool) if final else (p["t"] + p["h"] + 5 < cutoff)
        idx = np.flatnonzero(mask)
        if np.unique(p["y"][past]).size < 2:
            continue
        info = {
            "block": month,
            "train_rows": int(past.sum()),
            "first_predicted_utc": None if final else p["keys"][idx[0]][0],
        }
        models = {"phase43": fit_reference(p, past)}
        if not final:
            oof["reference"][idx] = reference(models["phase43"], p, idx)
            teacher_predictions(p, mask, fit_teacher(p, past), teacher)
        m = np.flatnonzero(past & p["active"] & np.isfinite(oof["reference"]))
        info["phase47_rows"] = len(m)
        if len(m) and np.unique(p["y"][m]).size == 2:
            models["phase47"] = fit47(p, m, oof["reference"][m])
            if not final:
                oof["phase47"][idx] = predict47(
                    models["phase47"], p, idx, oof["reference"][idx]
                )
        eligibility = (
            past[:, None] & np.isfinite(p["echo_y"]) & np.isfinite(p["station_y"])
        )
        info["paired_radar_station_rows"] = int(eligibility.sum())
        info["distillation_rows"] = int(np.isfinite(teacher[past]).sum())
        if (
            info["distillation_rows"]
            and np.unique(p["station_y"][eligibility]).size == 2
        ):
            models["experts"] = fit_experts(p, past, teacher)
            if not final:
                for name, prob in predict_experts(models["experts"], p, idx).items():
                    experts[name][idx] = prob
        m = np.flatnonzero(
            past
            & p["active"]
            & np.isfinite(oof["phase47"])
            & np.isfinite(experts["radar"])
        )
        info["phase49_rows"] = len(m)
        if len(m) and np.unique(p["y"][m]).size == 2 and len(set(p["h"][m])) == 3:
            packet = blend_panel(
                p,
                m,
                oof["phase47"][m],
                {k: v[m] for k, v in experts.items()},
                p["y"][m],
            )
            models["phase49"] = blends.fit(
                "signed_roles", packet, np.ones(len(m), bool)
            )
            if not final:
                packet = blend_panel(
                    p, idx, oof["phase47"][idx], {k: v[idx] for k, v in experts.items()}
                )
                oof["learned"][idx] = blends.predict(models["phase49"], packet)
        m = np.flatnonzero(past & p["active"] & np.isfinite(oof["learned"]))
        info["phase51_rows"] = len(m)
        history.append(info)
        print(info, flush=True)
        if final:
            models["phase51"] = fit51(p, m, oof["learned"][m])
            return models, history
    raise RuntimeError("Final fit missing")


def predict(models, p):
    idx = np.arange(len(p["keys"]))
    base = reference(models["phase43"], p, idx)
    station = predict47(models["phase47"], p, idx, base)
    packet = blend_panel(p, idx, station, predict_experts(models["experts"], p, idx))
    fixed = blends.predict({"method": "equal_roles"}, packet)
    learned = blends.predict(models["phase49"], packet)
    full = forecast51(models["phase51"], p, idx, learned)
    return {
        "phase43": base,
        "phase47": station,
        "phase49_fixed": fixed,
        "phase49_learned": learned,
        "phase51_half": (full + learned) / 2,
        "phase51_full": full,
        "phase52_regime": np.where(p["route"] & p["active"], fixed, full),
    }


def run(directory, archive, out):
    p = panel(directory, "train")
    add_training_targets(p, archive)
    out.mkdir(parents=True, exist_ok=True)
    models, history = train(p)
    fit = out / "models.joblib"
    joblib.dump(models, fit, compress=3)
    frozen_sha = checksum(fit)
    summary = {
        "dataset_manifest_sha256": checksum(directory / "manifest.json"),
        "train_sha256": checksum(directory / "train.csv.gz"),
        "gauge_archive_sha256": checksum(RESEARCH / "32-maximum/gauge.csv.gz"),
        "station_radar_archive_sha256": checksum(archive),
        "model_sha256": frozen_sha,
        "training_rows": len(p["y"]),
        "train_station_counts": np.isfinite(p["station_y"]).sum(axis=0).tolist(),
        "folds": history,
        "candidates": {},
    }
    valid = panel(directory, "eval")
    if max(p["t"] + p["h"] + 5) >= min(valid["t"]):
        raise ValueError("Train overlaps evaluation")
    pred = predict(joblib.load(fit), valid)
    for name, prob in pred.items():
        write_rows(
            out / (name + ".csv.gz"),
            ("issue_utc", "lead_min", "p_rain"),
            [(*key, v) for key, v in zip(valid["keys"], prob, strict=True)],
        )
    truth = read_values(directory / "eval.csv.gz", "rain")
    base = brier(truth, read_values(directory / "incumbent.csv.gz", "p_rain"))
    summary.update(champion_brier=base, eval_rows=len(truth))
    for name in pred:
        f = out / (name + ".csv.gz")
        verdict = compare(directory, f)
        value = brier(truth, read_values(f, "p_rain"))
        summary["candidates"][name] = {
            "brier": value,
            "change_pct": 100 * (value / base - 1),
            "verdict": verdict,
            "sha256": checksum(f),
        }
        print(name, verdict, flush=True)
    (out / "results.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATA / "v1-preview")
    parser.add_argument("--station-radar-archive", type=Path, required=True)
    parser.add_argument(
        "--output", type=Path, default=DEFAULT_DATA / "comparisons/v1-preview/retrained"
    )
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.dataset, args.station_radar_archive, args.output)
