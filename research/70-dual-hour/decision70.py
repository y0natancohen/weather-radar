"""Reproduce the regional and matched hour decisions from checked-in evidence."""

import csv
import hashlib
import io
import json
import math
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(HERE.parent / "66-coast-transfer")]
import decision66 as previous
import predictor
from decisions import best_threshold, counts, evaluate
from rain_target import TARGET, labels, observed, require_target
from score import CONTENT_SHA256, LEADS, brier, checksum, read_values

from serving import transitions

study = previous.study
BASE = study.REGIONAL / "lead60.npz"
MODEL = "tel_aviv_unified_v6"
PREDICTOR = "station_grid_v6"
GRID = "regional_transitions_v2"


def read(path):
    return json.loads(path.read_bytes())


def evidence():
    prior = read(study.REGIONAL / "decision.json")["60"]
    if checksum(BASE) != prior["sha256"]:
        raise ValueError("Changed Phase 64 evidence")
    with np.load(BASE) as data:
        sample = dict(data)
    y = labels(sample["readings"].ravel(), np.arange(len(sample["issue"])) * 5 + 2)
    if np.any(y < 0):
        raise ValueError("Incomplete regional outcome")
    return sample, y


def validate(inputs, stamps, n):
    if (
        len(stamps) != n
        or not (np.diff(stamps) > 0).all()
        or (stamps % 300).any()
        or inputs.shape != (n, 24)
        or not np.all(inputs[:, :3] == [0, 0, 1])
    ):
        raise ValueError("Expected an ordered +60 feature panel")


def check_predictions(inputs, p, tolerance):
    if p.shape != (len(inputs),) or not np.all((p >= 0) & (p <= 1)):
        raise ValueError("Invalid +60 probabilities")
    # Preserve original values at alert ties even when another BLAS changes the last bit.
    np.testing.assert_allclose(
        transitions.neural_probability(inputs), p, rtol=0, atol=tolerance
    )


def latest(data):
    times = data["new_issue"]
    validate(data["new_features60"], times, len(times))
    check_predictions(data["new_features60"], data["new_neural60"], 1e-12)
    # Some original forecast issues gained complete labels only after the first export.
    if (
        not len(times)
        or times[0] <= data["issue"].max()
        or times[-1] > data["new_until"]
    ):
        raise ValueError("Expected receipt issues only")
    station = data["new_coast"]
    current = data["new_current"]
    readings = data["new_readings"]
    shares = data["new_shares"]
    n = len(times)
    if (
        station.shape != (n, 3)
        or current.shape != (n, 3)
        or readings.shape != (n, 3, 5)
        or shares.shape != (n, 3, 4)
        or not np.all((current >= 0) & (current <= 1))
        or not np.all((shares >= 0) & (shares <= 1))
        or not np.all(
            np.isnan(station).all(axis=1)
            | ((station >= 0) & (station <= 1)).all(axis=1)
        )
        or not np.all(np.isnan(readings) | (np.isfinite(readings) & (readings >= 0)))
    ):
        raise ValueError("Invalid recent observations")
    np.testing.assert_allclose(shares.sum(axis=2), 1, atol=1e-12, rtol=0)
    gauge = {}
    for t, row in zip(times.tolist(), readings.tolist(), strict=True):
        for h, window in zip(LEADS, row, strict=True):
            for k, rain in enumerate(window, h - 2):
                if np.isnan(rain):
                    continue
                if (
                    gauge.setdefault(t + k * 60, rain) != rain
                    or t + k * 60 > data["new_until"]
                ):
                    raise ValueError("Conflicting or future gauge reading")
    y = np.array([observed(gauge, t + 3600, unit=60) for t in times.tolist()])
    valid = np.array([v is not None for v in y])
    matched = valid & np.isfinite(station[:, 0])
    supplement = study.load_archive(previous.RECENT)["rows"]
    ledger = {
        "n": n,
        "complete": int(valid.sum()),
        "matched": int(matched.sum()),
        "wet": int((y[valid] > 0).sum()),
        "matched_wet": int((y[matched] > 0).sum()),
        "supplement_issues": len(supplement),
        "supplement_matched": int(
            np.isin(times[matched], [r[0] for r in supplement]).sum()
        ),
        "source": str(data["new_source"]),
        "until": int(data["new_until"]),
    }
    return {"y": y, "gauge": gauge, "valid": valid, "match": matched, "summary": ledger}


def regional(sample, y, p, data, extra):
    wet = y > 0
    test = np.isin(sample["split"], ["historical", "receipt"])
    w = sample["weight"]
    report = read(HERE.parent / "68-transfer/results.json")
    require_target(report)
    if report["base"] != checksum(ROOT / "serving/regional.json"):
        raise ValueError("Unexpected regional comparator")
    pooled = report["leads"]["60"]["pooled"]
    scores = {}
    for name, values in (("current", sample["p"]), ("nn_dual", p)):
        loss = float(np.average((values[test] - wet[test]) ** 2, weights=w[test]))
        if test.sum() != pooled["n"] or not math.isclose(
            loss, pooled["scores"][name]["brier"], rel_tol=0, abs_tol=1e-12
        ):
            raise ValueError("Unpaired regional comparison")
        scores[name] = loss
    m = extra["valid"]
    receipt_wet = extra["y"][m] > 0
    full = {}
    recent = {}
    alerts = {}
    wet_totals = np.r_[wet[test], receipt_wet]
    test_weights = np.r_[w[test], np.ones(len(receipt_wet), int)]
    cutoffs = read(HERE.parent / "68-transfer/selection.json")["60"]["cutoffs"]
    earlier = {"current": sample["p"][test], "nn_dual": p[test]}
    for key, values in (
        ("current", data["new_current"][m, 2]),
        ("nn_dual", data["new_neural60"][m]),
    ):
        loss = (values - receipt_wet) ** 2
        recent[key] = float(loss.mean())
        forecast = np.r_[earlier[key], values]
        alerts[key] = counts(
            zip(
                np.repeat(forecast, test_weights).tolist(),
                np.repeat(wet_totals, test_weights).tolist(),
                strict=True,
            ),
            cutoffs[key],
        )

        full[key] = float(
            (scores[key] * w[test].sum() + loss.sum()) / (w[test].sum() + len(loss))
        )
    if not full["nn_dual"] < full["current"]:
        raise ValueError("Regional candidate did not win")
    p = np.r_[p, data["new_neural60"][m]]
    w = np.r_[w, np.ones(len(receipt_wet), int)]
    wet = np.r_[wet, receipt_wet]
    pairs = list(zip(np.repeat(p, w).tolist(), np.repeat(wet, w).tolist(), strict=True))
    cutoff = best_threshold(pairs)
    return {
        "earlier_cutoff_alerts": alerts,
        "test_n": len(wet_totals),
        "original": scores,
        "recent": recent,
        "pooled": full,
        "n": len(wet),
        "release_threshold": cutoff,
        "refit": counts(pairs, cutoff),
    }


def csv_bytes(forecasts):
    data = io.StringIO(newline="")
    writer = csv.writer(data)
    writer.writerow(["issue_utc", "lead_min", "p_rain"])
    for (stamp, h), p in sorted(forecasts.items()):
        writer.writerow([stamp, h, p])
    return data.getvalue().encode()


def mix(station, radar, w):
    return 1 - predictor.blend(1 - station, 1 - radar, w)


def benchmark(data):
    motion = read_values(study.MOTION / "predictions.csv.gz", "p_rain")
    times = sorted({t for t, h in motion})
    np.testing.assert_array_equal(
        [int(datetime.fromisoformat(t).timestamp()) for t in times], data["times"]
    )
    truth = {
        (t, h): float(data["truth"][i, j])
        for i, t in enumerate(times)
        for j, h in enumerate(LEADS)
    }
    if len(truth) != len(motion) or not np.isin(data["truth"], [0, 1]).all():
        raise ValueError("Invalid benchmark rows")
    station = np.array([motion[t, 60] for t in times])
    v4 = read(previous.HERE / "decision.json")
    baseline = read(previous.PRIOR / "decision.json")["weight"]
    refit = study.weight(station, data["forecast"], data["truth"][:, 2])
    shared = motion.copy()
    for t, row in zip(times, data["base"], strict=True):
        shared[t, 30] = predictor.blend(motion[t, 30], row[1], v4["weight"])
    result = {}
    for name, r, w in (
        ("v4", data["base"][:, 2], baseline),
        ("fixed", data["forecast"], baseline),
        ("refit", data["forecast"], refit),
    ):
        new = mix(station, r, w)
        submission = dict(shared)
        submission.update({(t, 60): p for t, p in zip(times, new, strict=True)})
        result[name] = (
            {
                "weight": w,
                "mean_brier": brier(truth, submission),
                "brier60": float(np.mean((new - data["truth"][:, 2]) ** 2)),
                "submission": hashlib.sha256(csv_bytes(submission)).hexdigest(),
            },
            submission,
        )
    if (
        result["v4"][0]["submission"] != v4["submission"]
        or result["v4"][0]["mean_brier"] != v4["v4"]
    ):
        raise ValueError("Cannot reproduce matched v4 benchmark score")
    return result


def receipt(stamps, p):
    source = study.load_archive(study.MOTION / "coast.json.gz")
    times, station, radar, gauge = study.receipts(source)
    take = np.isin(stamps, times)
    np.testing.assert_array_equal(stamps[take], times)
    if len(times) != 569:
        raise ValueError("Changed matched archive")
    outcomes = [observed(gauge, t + 3600, unit=60) for t in times.tolist()]
    if None in outcomes:
        raise ValueError("Incomplete matched +60 target")
    v4 = read(previous.HERE / "decision.json")
    early = predictor.blend(station[:, 1], radar[30][0], v4["weight"])
    common = dict(source, model=MODEL, minutes=sorted(gauge.items()))
    return common, times, station, early, radar[60], np.array(outcomes), p[take]


def extended(data, extra):
    common, times, station, early, (base, shares), outcomes, nn = receipt(
        data["issue"], data["p"]
    )
    matched = extra["match"]
    radar = data["new_current"][matched]
    more = data["new_coast"][matched]
    gauge = dict(common["minutes"])
    for t, mm in extra["gauge"].items():
        if gauge.setdefault(t, mm) != mm:
            raise ValueError("Conflicting observations across panels")
    common["minutes"] = sorted(gauge.items())
    new_early = predictor.blend(
        more[:, 1], radar[:, 1], read(previous.HERE / "decision.json")["weight"]
    )
    return (
        common,
        np.r_[times, data["new_issue"][matched]],
        np.vstack([station, more]),
        np.r_[early, new_early],
        (np.r_[base, radar[:, 2]], np.vstack([shares, data["new_shares"][matched, 2]])),
        np.r_[outcomes, extra["y"][matched].astype(int)],
        np.r_[nn, data["new_neural60"][matched]],
    )


def archive(common, times, station, early, wet):
    return dict(
        common,
        issues=[
            [int(t), [float(s[0]), float(p), float(q)]]
            for t, s, p, q in zip(times, station, early, wet, strict=True)
        ],
    )


def coast(panel, candidates):
    common, times, station, early, (base, _), outcomes, nn = panel
    results = {}
    for name, (stats, _) in candidates.items():
        r = base if name == "v4" else nn
        wet = mix(station[:, 2], r, stats["weight"])
        replay = archive(common, times, station, early, wet)
        replay["benchmark_sha256"] = stats["submission"]
        cutoff = evaluate(replay, LEADS, 0)["leads"]["60"]
        results[name] = (
            {
                **stats,
                "receipt_brier": float(np.mean((wet - (outcomes > 0)) ** 2)),
                "original_brier": float(
                    np.mean((wet[:569] - (outcomes[:569] > 0)) ** 2)
                ),
                "signal": cutoff,
            },
            replay,
        )
    earlier = read(previous.PRIOR / "decision.json")["receipt"]["all"]
    if not math.isclose(
        results["v4"][0]["original_brier"], earlier["blend"], abs_tol=1e-12, rel_tol=0
    ):
        raise ValueError("Changed v4 receipt score")
    return results


def decide(arms):
    base = arms["v4"]
    winners = [
        k
        for k in ("fixed", "refit")
        if arms[k]["mean_brier"] < base["mean_brier"]
        and arms[k]["receipt_brier"] < base["receipt_brier"]
    ]
    if not winners:
        raise ValueError("No paired matched win")
    return min(winners, key=lambda k: arms[k]["mean_brier"])


def comparison(path):
    sample, y = evidence()
    with np.load(path) as f:
        data = dict(f)
    np.testing.assert_array_equal(sample["issue"], data["issue"])
    validate(data["x"], data["issue"], len(y))
    validate(data["features"], data["times"], 561)
    check_predictions(data["x"], data["p"], 1e-12)
    check_predictions(data["features"], data["forecast"], 1e-12)
    if (
        data["issue"][sample["split"] == "receipt"].min()
        <= data["times"].max() + 62 * 60
    ):
        raise ValueError("Overlapping benchmark and receipt issues")
    extra = latest(data)
    grid = regional(sample, y, data["p"], data, extra)
    candidates = benchmark(data)
    panel = extended(data, extra)
    pairs = coast(panel, candidates)
    arms = {k: s for k, (s, _) in pairs.items()}
    choice = decide(arms)
    # The fit uses full precision. Even a sub-tolerance difference at an
    # inclusive cutoff must preserve the recorded alerts on every reader.
    cutoff = grid["release_threshold"]
    actual = transitions.neural_probability(data["x"])
    more = transitions.neural_probability(data["new_features60"])
    np.testing.assert_array_equal(actual >= cutoff, data["p"] >= cutoff)
    np.testing.assert_array_equal(more >= cutoff, data["new_neural60"] >= cutoff)
    _, times, station, _, _, _, archived = panel
    take = np.isin(data["issue"], times)
    expected = np.r_[actual[take], more[extra["match"]]]
    weight = arms[choice]["weight"]
    station_cutoff = arms[choice]["signal"]["release_threshold"]
    np.testing.assert_array_equal(
        mix(station[:, 2], expected, weight) >= station_cutoff,
        mix(station[:, 2], archived, weight) >= station_cutoff,
    )
    return (
        {
            "target_id": TARGET,
            "benchmark": CONTENT_SHA256,
            "model": MODEL,
            "fit": checksum(transitions.FIT_PATH),
            "features": checksum(path),
            "grid": grid,
            "latest": extra["summary"],
            "arms": arms,
            "selected": choice,
        },
        candidates,
        pairs,
    )


FROZEN_CONFIG = read(HERE.parent / "unified/champion-v6.json")


def release():
    result, _, _ = comparison(HERE / "lead60.npz")
    if read(HERE / "decision.json") != result:
        raise ValueError("Changed +60 decision")
    arm = result["arms"][result["selected"]]
    if (
        FROZEN_CONFIG["model"] != MODEL
        or FROZEN_CONFIG["predictor"] != PREDICTOR
        or FROZEN_CONFIG["grid"] != GRID
        or arm["weight"] != predictor.REGIONAL_WEIGHT_60
    ):
        raise ValueError("Unexpected +60 serving configuration")
    policy = read(HERE.parent / "unified/thresholds-v5.json")
    policy["grid"]["model"] = GRID
    policy["grid"]["thresholds"]["60"] = result["grid"]["release_threshold"]
    policy["coast"]["predictor"] = PREDICTOR
    policy["coast"]["thresholds"]["60"] = arm["signal"]["release_threshold"]
    return policy


if __name__ == "__main__":
    print(json.dumps(release(), allow_nan=False, indent=2, sort_keys=True))
