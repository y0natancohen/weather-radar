"""Test the v3 matched Coast blend at the two shorter production horizons."""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.special import softmax

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "65-coast60"), str(HERE.parents[1] / "serving")]
from calibration import horizon_models
from decision65 import (
    LEADS,
    MOTION,
    REGIONAL,
    REGIONAL_WEIGHT_60,
    Scorer,
    load_archive,
    read_values,
    release,
    wet60,
)
from decisions import best_threshold, counts
from rain_target import observed


def weight(c, r, y):
    delta = r - c
    denominator = np.sum(delta**2)
    if not denominator:
        raise ValueError("No expert disagreement to fit")
    return float(np.clip(np.sum((y - c) * delta) / denominator, 0, 1))


def configurations(h, c, r, y):
    fixed = REGIONAL_WEIGHT_60
    options = {"motion": (0, 0), "regional": (1, 1), "phase65": (fixed, fixed)}
    if h == 60:
        if not np.isclose(weight(c, r, y), fixed, atol=1e-12, rtol=0):
            raise ValueError("Different Phase 65 weight")
        return options
    w = weight(c, r, y)
    options["fitted"] = (w, w)
    if h == 30:
        options["half"] = (w / 2, w / 2)
    options["direction"] = tuple(weight(c[m], r[m], y[m]) for m in (r < c, r > c))
    return options


def mix(c, r, weights):
    w = np.where(r < c, weights[0], weights[1])
    return (1 - w) * c + w * r


def receipts(coast):
    gauge = dict(coast["minutes"])
    station = dict(coast["issues"])
    beta = json.loads((HERE.parents[1] / "serving/regional.json").read_bytes())[
        "coefficients"
    ]
    issues = None
    radar = {}
    for h in LEADS:
        with np.load(REGIONAL / f"lead{h}.npz") as data:
            m = (data["split"] == "receipt") & np.isin(data["issue"], list(station))
            t = data["issue"][m]
            if issues is not None:
                np.testing.assert_array_equal(t, issues)
            issues = t
            for stamp, readings in zip(
                t.tolist(), data["readings"][m].tolist(), strict=True
            ):
                for k, v in enumerate(readings, h - 2):
                    if gauge.setdefault(stamp + k * 60, v) != v:
                        raise ValueError("Conflicting verification minute")
            logits = data["features"][m] @ beta[str(h)]
            p = data["p"][m]
            np.testing.assert_allclose(
                p, 1 - softmax(logits, axis=1)[:, 0], rtol=0, atol=1e-12
            )
            radar[h] = (p, softmax(logits[:, 1:], axis=1))
    return issues, np.array([station[t] for t in issues]), radar, gauge


def interval(times, diff):
    _, day = np.unique(times // 86400, return_inverse=True)
    size = np.bincount(day)
    draws = np.random.default_rng(65).integers(len(size), size=(5000, len(size)))
    means = np.bincount(day, weights=diff)[draws].sum(axis=1) / size[draws].sum(axis=1)
    return np.quantile(means, [0.025, 0.975]).tolist()


def panel(h, times, split, gauge, c, r, shares, options):
    from unified.experiment import Row, diagnostics

    rows = [
        Row(t, h, observed(gauge, t + h * 60, unit=60), observed(gauge, t, unit=60), {})
        for t in times.tolist()
    ]
    if any(row.label is None for row in rows):
        raise ValueError("Missing centered outcome")
    y = np.array([row.label for row in rows])
    wet = y > 0
    fit = times + 62 * 60 < split - 6 * 3600
    hold = times >= split
    station = horizon_models()[h][1]
    report = {}
    for name, weights in options.items():
        w = np.where(r < c, *weights)
        p = wet60(c, r) if name == "phase65" else mix(c, r, weights)
        masses = ((1 - w) * c)[:, None] * station + (w * r)[:, None] * shares
        dist = np.column_stack((1 - p, masses))
        np.testing.assert_allclose(dist.sum(axis=1), 1, atol=1e-10, rtol=0)
        loss = (p - wet) ** 2
        delta = loss - (c - wet) ** 2
        cutoff = best_threshold(
            list(zip(p[fit].tolist(), wet[fit].tolist(), strict=True))
        )
        result = {"weights": weights, "early_cutoff": cutoff}
        for key, m in (("all", np.ones_like(hold)), ("holdout", hold)):
            cdf = dist[m].cumsum(axis=1)[:, :4]
            gap = w[m] * (1 - w[m]) * (c[m] - r[m]) ** 2
            expert = w[m] * ((r[m] - wet[m]) ** 2 - (c[m] - wet[m]) ** 2)
            np.testing.assert_allclose(delta[m], expert - gap, atol=1e-14, rtol=0)
            result[key] = {
                "n": int(m.sum()),
                "wet": int(wet[m].sum()),
                "brier": float(loss[m].mean()),
                "rps": float(((cdf - (y[m, None] <= np.arange(4))) ** 2).mean()),
                "mean_probability": float(p[m].mean()),
                "interval": interval(times[m], delta[m]),
                "expert_term": float(expert.mean()),
                "disagreement_term": float(gap.mean()),
                "slices": diagnostics(
                    [row for row, keep in zip(rows, m, strict=True) if keep],
                    gauge,
                    delta[m].tolist(),
                ),
            }
        result["holdout"]["alerts"] = counts(
            zip(p[hold].tolist(), wet[hold].tolist(), strict=True), cutoff
        )
        report[name] = result
    return report


def interpolate(c30, c60):
    return (c30 + 2 * c60) / 3


def fifty_inputs(c30, c60, r30, r60):
    return (
        interpolate(c30, wet60(c60, r60)),
        interpolate(c30, c60),
        interpolate(r30, r60),
    )


def fifty(scorer, motion, regional, times, station, radar, gauge, split, thirty):
    # Only the label comes from the earlier row. Both forecasts use the same current issue.
    targets = {
        int(datetime.fromisoformat(t).timestamp()) + 3600: y
        for (t, h), y in scorer.truth.items()
        if h == 60
    }
    history = []
    for t, h in sorted(scorer.truth):
        target = int(datetime.fromisoformat(t).timestamp()) + 3000
        if h == 30 and target in targets:
            history.append(
                (
                    motion[t, 30],
                    motion[t, 60],
                    regional[t, 30],
                    regional[t, 60],
                    targets[target],
                )
            )
    c30, c60, r30, r60, y = np.array(history).T
    base, c, r = fifty_inputs(c30, c60, r30, r60)
    options = configurations(50, c, r, y)
    labels = [observed(gauge, int(t) + 3000, unit=60) for t in times]
    valid = np.array([v is not None for v in labels])
    wet = np.array([v > 0 for v in labels if v is not None])
    receipt, coast, grid = fifty_inputs(
        station[:, 1], station[:, 2], radar[30][0], radar[60][0]
    )
    predictions = {"v3_interpolation": (base, receipt)}
    for name, w in options.items():
        predictions[name] = (mix(c, r, w), mix(coast, grid, w))
    for name, w in thirty.items():
        if name not in ("phase65", "fitted", "direction", "half"):
            continue
        p = interpolate(
            mix(station[:, 1], radar[30][0], w["weights"]),
            wet60(station[:, 2], radar[60][0]),
        )
        q = interpolate(mix(c30, r30, w["weights"]), wet60(c60, r60))
        predictions["transfer30_" + name] = (q, p)
    out = {}
    for name, (fit, p) in predictions.items():
        loss = (p[valid] - wet) ** 2
        diff = loss - (receipt[valid] - wet) ** 2
        held = times[valid] >= split
        out[name] = {
            "fit_brier": float(np.mean((fit - y) ** 2)),
            "all": float(loss.mean()),
            "holdout": float(loss[held].mean()),
            "interval": interval(times[valid], diff),
        }
    return {
        "fit_n": len(history),
        "weights": options,
        "n": len(wet),
        "wet": int(wet.sum()),
        "holdout_n": int(held.sum()),
        "holdout_wet": int(wet[held].sum()),
        "scores": out,
    }


def sensitivity(h, times, c, r, y):
    days = times // 86400
    estimates = {"fitted": [], "direction": []}
    if h == 30:
        estimates["half"] = []
    for day in np.unique(days):
        # Purge six hours around each held day plus the longest label window.
        test = days == day
        train = (times + 62 * 60 < day * 86400 - 6 * 3600) | (
            times >= (day + 1) * 86400 + 6 * 3600 + 62 * 60
        )
        options = configurations(h, c[train], r[train], y[train])
        for name, folds in estimates.items():
            weights = options[name]
            change = (mix(c[test], r[test], weights) - y[test]) ** 2 - (
                c[test] - y[test]
            ) ** 2
            folds.append((weights, change))
    return {
        name: {
            "folds": len(folds),
            "delta": float(np.concatenate([d for _, d in folds]).mean()),
            "minimum": np.min([w for w, _ in folds], axis=0).tolist(),
            "maximum": np.max([w for w, _ in folds], axis=0).tolist(),
        }
        for name, folds in estimates.items()
    }


def run(directory, regional):
    if json.loads((HERE.parent / "unified/thresholds-v3.json").read_bytes()) != release():
        raise ValueError("Expected v3 and its calibrated thresholds")
    scorer = Scorer(directory)
    motion = read_values(MOTION / "predictions.csv.gz", "p_rain")
    if regional.keys() != scorer.truth.keys() or motion.keys() != scorer.truth.keys():
        raise ValueError("Mismatched evaluation keys")
    coast = load_archive(MOTION / "coast.json.gz")
    times, station, radar, gauge = receipts(coast)
    if (
        times.min()
        <= max(datetime.fromisoformat(t).timestamp() for t, h in scorer.truth) + 62 * 60
    ):
        raise ValueError("Overlapping training and evaluation")
    release_scores = json.loads((HERE.parent / "65-coast60/decision.json").read_bytes())
    benchmark = json.loads((REGIONAL / "benchmark.json").read_bytes())
    results = {}
    for j, h in enumerate(LEADS):
        keys = sorted(k for k in scorer.truth if k[1] == h)
        c, r, y = (
            np.array([values[k] for k in keys])
            for values in (motion, regional, scorer.truth)
        )
        np.testing.assert_allclose(
            np.mean((r - y) ** 2),
            benchmark["candidate"]["leads"][str(h)],
            rtol=0,
            atol=1e-12,
        )
        options = configurations(h, c, r, y)
        report = panel(
            h, times, coast["holdout_start"], gauge, station[:, j], *radar[h], options
        )
        for name, weights in options.items():
            report[name]["fit_brier"] = float(np.mean((mix(c, r, weights) - y) ** 2))
        if h != 60:
            stamps = np.array(
                [int(datetime.fromisoformat(t).timestamp()) for t, _ in keys]
            )
            for name, check in sensitivity(h, stamps, c, r, y).items():
                report[name]["leave_day_out"] = check
        results[str(h)] = report
    for key, scores in release_scores["receipt"].items():
        for model, field in (("motion", "motion"), ("phase65", "blend")):
            np.testing.assert_allclose(
                results["60"][model][key]["brier"], scores[field], atol=1e-14, rtol=0
            )
    for period in ("all", "holdout"):
        current = (
            sum(
                results[h][name][period]["brier"]
                for h, name in (("15", "motion"), ("30", "motion"), ("60", "phase65"))
            )
            / 3
        )
        for name in ("phase65", "fitted", "direction", "half"):
            report = results["30"][name][period]
            report["future_brier"] = (
                current
                + (report["brier"] - results["30"]["motion"][period]["brier"]) / 3
            )
        results["30"]["motion"][period]["future_brier"] = current
    results["50"] = fifty(
        scorer,
        motion,
        regional,
        times,
        station,
        radar,
        gauge,
        coast["holdout_start"],
        results["30"],
    )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    from benchmark_grid import paired_forecasts

    pairs = paired_forecasts(Scorer(args.directory), 4)
    result = run(args.directory, {key: v[1] for key, v in pairs.items()})
    (HERE / "results.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
