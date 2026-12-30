"""Score the approved matched +30 blend against v3 and replay its rain signal."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import transfer66 as study
from decision65 import HERE as PRIOR
from decision65 import promote_submission, wet60
from decisions import counts, evaluate
from predictor import REGIONAL_WEIGHT_30, wet30
from rain_target import observed
from score import LEADS, Scorer, brier, checksum, read_values

HERE = study.HERE
RECENT = HERE / "coast-20261218.json.gz"
MODEL = "tel_aviv_unified_v4"


def archive():
    coast = study.load_archive(study.MOTION / "coast.json.gz")
    times, station, radar, gauge = study.receipts(coast)
    pairs = []
    for t, (p15, p30, p60), r30, r60 in zip(
        times.tolist(),
        station.tolist(),
        radar[30][0].tolist(),
        radar[60][0].tolist(),
        strict=True,
    ):
        pairs.append((t, [p15, p30, wet60(p60, r60)], r30))
    for t, forecasts, regional, minutes in study.load_archive(RECENT)["rows"]:
        if t <= pairs[-1][0] or len(minutes) != 5:
            raise ValueError("Overlapping or malformed supplemental issue")
        for k, mm in enumerate(minutes, 28):
            if mm is not None and gauge.setdefault(t + k * 60, mm) != mm:
                raise ValueError("Conflicting verification minute")
        pairs.append((t, forecasts, regional))
    issues = []
    rows = []
    for t, (p15, p30, p60), regional in pairs:
        if not (0 <= p30 <= 1 and 0 <= regional <= 1):
            raise ValueError("Invalid expert probability")
        p = wet30(p30, regional)
        issues.append([t, [p15, p, p60]])
        label = observed(gauge, t + 1800, unit=60)
        if label is not None:
            rows.append((p30, p, label > 0))
    return dict(coast, model=MODEL, issues=issues, minutes=sorted(gauge.items())), rows


def receipt(rows, prior):
    before, after = [
        math.fsum((r[j] - r[2]) ** 2 for r in rows) / len(rows) for j in (0, 1)
    ]
    if not after < before:
        raise ValueError("No receipt +30 improvement over v3")
    return {
        "n": len(rows),
        "v3": before,
        "v4": after,
        "previous_signal": counts([(p, wet) for p, _, wet in rows], prior),
    }


def benchmark(directory, regional, replay):
    scorer = Scorer(directory)
    old = read_values(study.MOTION / "predictions.csv.gz", "p_rain")
    if regional.keys() != scorer.truth.keys() or old.keys() != scorer.truth.keys():
        raise ValueError("Mismatched benchmark keys")
    for t, h in old:
        if h == 60:
            old[t, h] = wet60(old[t, h], regional[t, h])
    baseline = brier(scorer.truth, old)
    if not math.isclose(
        baseline,
        json.loads((PRIOR / "decision.json").read_bytes())["blend_brier"],
        rel_tol=0,
        abs_tol=1e-12,
    ):
        raise ValueError("Failed to reproduce v3")
    keys = sorted(k for k in old if k[1] == 30)
    fitted = study.weight(
        *(
            np.array([values[k] for k in keys])
            for values in (old, regional, scorer.truth)
        )
    )
    if not math.isclose(fitted, REGIONAL_WEIGHT_30, abs_tol=1e-12, rel_tol=0):
        raise ValueError("Benchmark does not reproduce the approved +30 weight")
    prediction = dict(old)
    for t, h in old:
        if h == 30:
            prediction[t, h] = wet30(old[t, h], regional[t, h])
    if not brier(scorer.truth, prediction) < baseline:
        raise ValueError("No improvement over v3 on v2-centered")
    report = promote_submission(directory, replay, prediction)
    return {
        "v3": baseline,
        "v4": report["candidate_brier"],
        "submission": report["candidate_sha256"],
        "decision": report["decisions"]["leads"]["30"],
    }


def release(directory=None):
    thresholds = study.release()
    study_fit = json.loads((HERE / "results.json").read_bytes())["30"]["fitted"]
    config = json.loads((HERE.parent / "unified/champion-v4.json").read_bytes())
    if config["model"] != MODEL or study_fit["weights"] != [REGIONAL_WEIGHT_30] * 2:
        raise ValueError("Expected the approved +30 blend")
    replay, rows = archive()
    diagnostic = receipt(rows, thresholds["coast"]["thresholds"]["30"])
    path = HERE / "decision.json"
    if directory:
        from benchmark_grid import paired_forecasts

        pairs = paired_forecasts(Scorer(directory), 4)
        result = benchmark(directory, {k: v[1] for k, v in pairs.items()}, replay)
        result.update(
            weight=REGIONAL_WEIGHT_30, receipt=diagnostic, recent_sha256=checksum(RECENT)
        )
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    result = json.loads(path.read_bytes())
    decision = evaluate(replay, LEADS, 0)["leads"]["30"]
    if (
        result["weight"] != REGIONAL_WEIGHT_30
        or result["receipt"] != diagnostic
        or result["recent_sha256"] != checksum(RECENT)
        or result["decision"] != decision
        or not result["v4"]
        < result["v3"]
        == json.loads((PRIOR / "decision.json").read_bytes())["blend_brier"]
    ):
        raise ValueError("Changed matched +30 decision")
    thresholds["coast"]["predictor"] = "station_grid_v4"
    thresholds["coast"]["thresholds"]["30"] = decision["release_threshold"]
    return thresholds


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", type=Path, help="Verified v2-centered directory")
    print(json.dumps(release(parser.parse_args().freeze), indent=2, sort_keys=True))
