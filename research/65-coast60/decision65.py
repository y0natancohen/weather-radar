"""Replay the matched Coast +60 decision against the deployed motion expert."""

import argparse
import csv
import gzip
import json
import math
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

HERE = Path(__file__).resolve().parent
REGIONAL = HERE.parent / "64-regional"
MOTION = HERE.parent / "coast-transfer/decision"
sys.path.insert(0, str(REGIONAL))
from decision import policy
from decisions import evaluate
from predictor import blend
from binary_replay import load_archive, prepare
from rain_target import observed
from score import LEADS, Scorer, brier, checksum, read_values

MODEL = "tel_aviv_unified_v3"
REGIONAL_WEIGHT_60 = 0.2642137976492278


def wet60(coast, regional):
    return 1 - blend(1 - coast, 1 - regional, REGIONAL_WEIGHT_60)


def matches(coast, data):
    gauge = dict(coast["minutes"])
    station = dict(coast["issues"])
    issues = []
    for t, split, p, readings in zip(
        data["issue"].tolist(),
        data["split"],
        data["p"].tolist(),
        data["readings"].tolist(),
        strict=True,
    ):
        if split != "receipt" or t not in station:
            continue
        for offset, amount in enumerate(readings, 58):
            if gauge.setdefault(t + offset * 60, amount) != amount:
                raise ValueError("Conflicting Coast verification minutes")
        p15, p30, p60 = station[t]
        issues.append([t, [p15, p30, wet60(p60, p)]])
    return dict(coast, model=MODEL, minutes=sorted(gauge.items()), issues=issues)


def scores(archive, coast):
    gauge = dict(archive["minutes"])
    station = dict(coast["issues"])
    result = {}
    for name, start in (("all", 0), ("holdout", archive["holdout_start"])):
        rows = []
        for t, forecasts in archive["issues"]:
            if t >= start:
                label = observed(gauge, t + 3600, unit=60)
                if label is None:
                    raise ValueError("Incomplete matched +60 outcome")
                rows.append((label > 0, station[t][-1], forecasts[-1]))
        loss = [
            math.fsum((row[j] - row[0]) ** 2 for row in rows) / len(rows)
            for j in (1, 2)
        ]
        result[name] = {
            "n": len(rows),
            "wet": sum(row[0] for row in rows),
            "motion": loss[0],
            "blend": loss[1],
        }
    if result["all"]["blend"] >= result["all"]["motion"]:
        raise ValueError("No improvement against matched Coast on receipt forecasts")
    return result


def benchmark(directory, archive, regional):
    scorer = Scorer(directory)
    motion = read_values(MOTION / "predictions.csv.gz", "p_rain")
    baseline = brier(scorer.truth, motion)
    if set(regional) != {t for t, h in motion if h == 60}:
        raise ValueError("Regional forecasts differ from the benchmark population")
    delta = np.array([regional[t] - motion[t, 60] for t in regional])
    residual = np.array([scorer.truth[t, 60] - motion[t, 60] for t in regional])
    fitted = np.clip(np.sum(residual * delta) / np.sum(delta**2), 0, 1)
    if not math.isclose(fitted, REGIONAL_WEIGHT_60, abs_tol=1e-12, rel_tol=0):
        raise ValueError("Benchmark does not reproduce the approved blend weight")
    prediction = dict(motion)
    for t, p in regional.items():
        prediction[t, 60] = wet60(motion[t, 60], p)
    if brier(scorer.truth, prediction) >= baseline:
        raise ValueError("No improvement over the deployed Coast forecast")
    report = promote_submission(directory, archive, prediction)
    return {
        "motion_brier": baseline,
        "blend_brier": report["candidate_brier"],
        "submission": report["candidate_sha256"],
        "decision": report["decisions"]["leads"]["60"],
    }


def promote_submission(directory, archive, prediction):
    with TemporaryDirectory() as work:
        csv_path = Path(work) / "predictions.csv"
        with csv_path.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["issue_utc", "lead_min", "p_rain"])
            for (t, h), p in sorted(prediction.items()):
                writer.writerow([t, h, p])
        replay = dict(archive, benchmark_sha256=checksum(csv_path))
        path = Path(work) / "archive.json.gz"
        with gzip.GzipFile(path, "wb", mtime=0) as stream:
            stream.write(json.dumps(replay, allow_nan=False).encode())
        report = prepare(directory, path, csv_path)
    if report["status"] != "pending_approval":
        raise ValueError("Benchmark rejected the blend")
    return report


def release(directory=None):
    thresholds, evidence = policy()
    if evidence != json.loads((REGIONAL / "decision.json").read_bytes()):
        raise ValueError("Changed regional decision archive")
    coast = load_archive(MOTION / "coast.json.gz")
    with np.load(REGIONAL / "lead60.npz") as data:
        archive = matches(coast, data)
    receipt = scores(archive, coast)
    path = HERE / "decision.json"
    if directory:
        from benchmark_grid import paired_forecasts

        pairs = paired_forecasts(Scorer(directory), 4)
        regional = {t: p[1] for (t, h), p in pairs.items() if h == 60}
        result = benchmark(directory, archive, regional)
        result.update(weight=REGIONAL_WEIGHT_60, receipt=receipt)
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    result = json.loads(path.read_bytes())
    decision = evaluate(archive, LEADS, 0)["leads"]["60"]
    motion = json.loads((MOTION / "coast.json").read_bytes())
    if (
        result["weight"] != REGIONAL_WEIGHT_60
        or result["receipt"] != receipt
        or result["decision"] != decision
        or not result["blend_brier"]
        < result["motion_brier"]
        == motion["candidate_brier"]
    ):
        raise ValueError("Coast +60 release differs from the scored decision")
    thresholds["coast"]["predictor"] = "station_grid_v3"
    thresholds["coast"]["thresholds"]["60"] = decision["release_threshold"]
    return thresholds


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", type=Path, help="Verified v2-centered directory")
    print(json.dumps(release(parser.parse_args().freeze), indent=2, sort_keys=True))
