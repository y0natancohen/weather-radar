"""Compare local radar, motion and station-aware extensions on the paired Coast panel."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from runpy import run_path

import coast_spatial
import motion
import numpy as np
import transfer
from compare59 import gauge
from motion import CENTER
from panel59 import (
    LEADS,
    ROOT,
    csv_rows,
    frozen,
    json_rows,
    minute,
    nowcast,
    phase57,
    probabilities,
)
from scipy.optimize import minimize
from scipy.special import expit
from score import TARGET, VERSION, Scorer, brier, read_values


def radar_features(patches, local, velocity):
    """Model-free designs keep all frozen fits out of the chronological stack."""
    projected = patches[:, 1].astype(float)
    latest, previous = np.sqrt(local[:, :, CENTER, CENTER].astype(float)).T
    delta = latest - previous
    point = projected[:, :, CENTER, CENTER]
    design = np.column_stack((np.ones(len(point)), np.sqrt(point[:, 0]), point[:, 1:]))
    mean = np.einsum(
        "ncyx,nyx->nc", projected, coast_spatial.motion_kernel(velocity[:, 1:])[:, 0]
    )
    return (
        design,
        np.column_stack((design, latest, delta)),
        np.column_stack((design, mean)),
    )


def ridge_predictions(designs, train, wet, test):
    baseline = np.full(len(wet), 0.5)
    coefficients = [transfer.fit(x[train], baseline, wet, penalty=1) for x in designs]
    return np.column_stack(
        [expit(x[test] @ w) for x, w in zip(designs, coefficients, strict=True)]
    ), coefficients


def folds(issues):
    if not (np.diff(issues) > 0).all():
        raise ValueError("Unordered or duplicate training issue")
    cuts = [
        np.searchsorted(issues, minute(day))
        for day in (
            "2025-01-23",
            "2025-02-15",
            "2025-08-01",
            "2025-11-20",
            "2026-01-01",
        )
    ]
    for left, right in zip(cuts, [*cuts[1:], len(issues)], strict=True):
        if left == 0 or right <= left or issues[left] - issues[left - 1] < 3 * 1440:
            raise ValueError("Expected a three-day purge between folds")
        yield slice(0, left), slice(left, right)


def stack(designs, issues, wet, train, test):
    oof, index = [], []
    for fit, validate in folds(issues[train]):
        oof.append(ridge_predictions(designs, fit, wet[fit], validate)[0])
        index.extend(range(validate.start, validate.stop))
    predictions = np.vstack(oof)
    result = minimize(
        lambda w: np.sum((predictions @ w - wet[index]) ** 2),
        np.full(len(designs), 1 / len(designs)),
        method="SLSQP",
        bounds=[(0, 1)] * len(designs),
        constraints={"type": "eq", "fun": lambda w: w.sum() - 1},
    )
    if not result.success:
        raise RuntimeError(result.message)
    final, coefficients = ridge_predictions(designs, train, wet, test)
    return final @ result.x, {
        "weights": result.x.tolist(),
        "fits": [w.tolist() for w in coefficients],
        "rows": len(index),
    }


def radar_variants(patches, local, velocity):
    growth, rank, persistence = np.moveaxis(patches, 2, 0)
    p57 = phase57(growth[:, 1:], rank[:, 1:], persistence[:, 1:])
    ranks = local.astype(float).transpose(1, 0, 2, 3)
    p59 = np.stack(
        [
            nowcast.predict(
                growth[:, j].astype(float),
                rank[:, j].astype(float),
                persistence[:, j].astype(float),
                *ranks,
            )[0]
            for j in range(4)
        ],
        axis=1,
    )
    axis = np.arange(-CENTER, CENTER + 1)
    kernel = np.exp(-0.5 * (axis[:, None] ** 2 + axis[None, :] ** 2))
    now = p59[:, 0, CENTER, CENTER]
    avg = np.einsum("nyx,yx->n", p59[:, 0], kernel / kernel.sum())
    pixels = patches.transpose(0, 3, 4, 1, 2).reshape(-1, 4, 3).astype(float)
    p58 = probabilities(pixels)["p58"][:, 0].reshape(p57[:, 0].shape)
    mixed = p57.copy()
    mixed[:, 0] = p58
    shifts = motion.spatial_difference(mixed)
    shifts[:, 0] += p58[:, CENTER, CENTER]
    new = motion.spatial_difference(p59[:, 1:])
    new[:, 0] += p59[:, 1, CENTER, CENTER]
    directional = np.einsum(
        "nhyx,nhyx->nh",
        mixed - mixed[:, :, CENTER, CENTER, None, None],
        coast_spatial.motion_kernel(velocity[:, 1:]),
    )
    directional[:, 0] += p58[:, CENTER, CENTER]
    latest, previous = np.sqrt(ranks[:, :, CENTER, CENTER])
    return now, avg, shifts, new, directional, latest - previous


def station_weight(coast, kfar):
    if len(coast) != 60 or any(not np.isfinite(mm) or mm < 0 for mm in coast):
        raise ValueError("Invalid Coast gauge window")
    if any(age < 30 or not np.isfinite(mm) or mm < 0 for age, mm in kfar):
        raise ValueError("Invalid Kfar observation")
    if max(coast[-10:]) > 0 or any(age < 40 and mm > 0 for age, mm in kfar):
        return 0.125
    return 0.25 if any(age < 40 for age, _ in kfar) else 0.375


def station_inputs(dataset, stamps):
    models = (
        frozen.replay.coast_binary.load_model(),
        frozen.replay.coast_blend.load_model(),
        frozen.challenger.load_fit(),
    )
    radar = frozen.radar_images(dataset, {"coast": frozen.lc.SITES["coast"]})
    names = {
        r["issue_utc"]: r["snapshot"] for r in csv_rows(dataset.verified("eval.csv.gz"))
    }
    masked, full_weight, masked_weight = [], [], []
    for stamp in stamps:
        snapshot = json_rows(dataset.verified(names[stamp]))
        if snapshot["issue_utc"] != stamp:
            raise ValueError("Snapshot clock mismatch")
        rows = snapshot["station_records"]
        kfar = [
            (minute(stamp) - frozen.lc.minute(row["date_for_sort"]), float(row["Rain"]))
            for row in rows
            if row["sid"] == "275" and row.get("Rain") not in (None, "", "-")
        ]
        full_weight.append(station_weight(snapshot["coast_mm"], kfar))
        masked_weight.append(station_weight(snapshot["coast_mm"], []))
        out = frozen.forecast(
            dict(snapshot, station_records=[r for r in rows if r["sid"] != "275"]),
            radar,
            models,
        )
        masked.append([out[str(h)]["champion"] for h in LEADS])
    return np.array(masked), np.array(full_weight), np.array(masked_weight)


def variants(base, weight, shifts, new, directional, trend, ensemble):
    def hybrid(radar, offset, share=0.25):
        pred = transfer.predict(offset[:, :, None], base, np.ones(1))
        pred[:, 0] = (1 - share) * base[:, 0] + share * radar
        return pred

    radar = shifts[:, 0]
    control = hybrid(radar, shifts)
    echo = control.copy()
    echo[:, 0] = transfer.predict(trend[:, None], control[:, 0], np.array([0.5]))
    return {
        "phase51": base,
        "hybrid": control,
        "02_local15": hybrid(new[:, 0], shifts),
        "03_local_later": hybrid(radar, new),
        "04_trend": echo,
        "05_motion": hybrid(directional[:, 0], directional),
        "07_station": hybrid(radar, shifts, weight),
        "08_stack": hybrid(ensemble, shifts),
    }


def run(directory, panel, hybrid_csv):
    scorer = Scorer(directory)
    benchmark = scorer.benchmark
    with np.load(panel) as data:
        issues, split = data["issue"], data["split"]
        train, test = split == "train", split == "eval"
        if (
            not np.all(train | test)
            or not np.all(np.diff(issues) > 0)
            or max(issues[train]) + 62 >= min(issues[test])
        ):
            raise ValueError("Invalid split")
        patches, local, velocity = data["patches"], data["local"], data["velocity"]
        if not all(
            np.isfinite(a).all() for a in (patches, local, velocity)
        ) or not np.all((local >= 0) & (local <= 16)):
            raise ValueError("Invalid radar panel")
        stamps = transfer.timestamps(issues[test])
        base = transfer.verified_matrix(
            read_values(benchmark.verified("incumbent.csv.gz"), "p_rain"), stamps
        )
        np.testing.assert_allclose(base, data["p51"][test], atol=1e-12, rtol=0)
        now, avg, shifts, new, directional, trend = radar_variants(
            patches[test], local[test], velocity[test]
        )
        np.testing.assert_allclose(now, data["p59"][test], atol=1e-12, rtol=0)
    train_y = transfer.verified_matrix(
        read_values(benchmark.verified("train.csv.gz"), "rain"),
        transfer.timestamps(issues[train]),
    )
    ensemble, details = stack(
        radar_features(patches, local, velocity), issues, train_y[:, 0], train, test
    )
    masked, station, hidden = station_inputs(benchmark, stamps)
    classes, mm, times = gauge(issues[test])
    now_y = classes[:, 0] > 0
    truth = transfer.verified_matrix(scorer.truth, stamps)
    np.testing.assert_array_equal(classes[:, 1:] > 0, truth)
    wet = truth == 1
    storm_ids = run_path(str(ROOT / "research/58-future/replay.py"))["storm_ids"]
    storms = storm_ids(mm, times[:, 1:][wet])
    groups = np.unique(storms)
    onset = (now_y == 0) & (truth[:, 0] == 1)
    out = {
        "target_id": TARGET,
        "version": VERSION,
        "leads": LEADS,
        "issues": len(stamps),
        "onset": int(onset.sum()),
        "storm_wet_pairs": [int((storms == k).sum()) for k in groups],
        "now_day_delta_95": transfer.summarize(
            issues[test], now_y[:, None], now[:, None], avg[:, None]
        )["paired_day_delta_95"],
        "stack": details,
        "now": {
            k: float(np.mean((p - now_y) ** 2))
            for k, p in [("phase59", now), ("01_smoothed", avg)]
        },
    }
    for group, reference, weights in [
        ("full", base, station),
        ("without_kfar", masked, hidden),
    ]:
        arms = variants(reference, weights, shifts, new, directional, trend, ensemble)
        if group == "full":
            locked = transfer.verified_matrix(read_values(hybrid_csv, "p_rain"), stamps)
            np.testing.assert_allclose(arms["hybrid"], locked, atol=1e-12, rtol=0)
            served = [
                coast_spatial.predict(p, patch, v)
                for p, patch, v in zip(base, patches[test], velocity[test], strict=True)
            ]
            np.testing.assert_allclose(arms["05_motion"], served, atol=1e-12, rtol=0)
        out[group] = {}
        for name, pred in arms.items():
            if not np.all((pred >= 0) & (pred <= 1)):
                raise ValueError(f"Invalid forecast in {name}")
            keyed = {
                (t, h): v
                for t, row in zip(stamps, pred, strict=True)
                for h, v in zip(LEADS, row, strict=True)
            }
            stats = transfer.summarize(issues[test], truth, arms["hybrid"], pred)
            out[group][name] = {
                "brier": brier(scorer.truth, keyed),
                "by_lead": stats["by_lead"],
                "paired_day_delta_95": stats["paired_day_delta_95"],
                "vs_phase51_day_delta_95": transfer.summarize(
                    issues[test], truth, reference, pred
                )["paired_day_delta_95"],
                "wet_brier": stats["wet_brier"],
                "storm_wet_brier": [
                    float(((pred[wet][storms == k] - 1) ** 2).mean()) for k in groups
                ],
                "dry_brier": stats["dry_brier"],
                "onset15": float(np.mean((pred[onset, 0] - 1) ** 2)),
            }
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "panel", "hybrid_csv", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    results = run(args.dataset, args.panel, args.hybrid_csv)
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
