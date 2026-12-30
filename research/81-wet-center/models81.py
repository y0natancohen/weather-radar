"""Freeze matched spatial forecasts before scoring the matched Coast issues."""

import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).resolve().parent
R = HERE.parent
sys.path[:0] = [str(R / "77-radar-intensity")]
import spatial_fit as fit
import replay_radar as radar
from replay_station import save
from score import checksum
from coast_data import open_history, reconstruct
from run_output import run_output

SCHEDULES = dict(
    short=[1, 0, 0], through=[1, 1, 0], full=[1, 1, 1], taper=[1, 0.5, 0.25], half=[0.5, 0.25, 0.125]
)
TARGETS = ("mean", "peak")
POOLS = ("all", "center")
CORE = [f"{pool}_{target}_{s}" for pool in POOLS for target in TARGETS for s in SCHEDULES]
PR70 = "all_mean_taper"
CENTER = "center_peak_through"
BASES = ["v7", "radar", "midpoint", "pr68", PR70, CENTER]
PREVIOUS = dict(
    zip(BASES, ["total_center", "v7_radar", "half", "near68", "spatial", "wet_center"], strict=True)
)


def dataset(root):
    with open_history(root / "history.npz") as source:
        data = reconstruct(source, "regional")
        panel = reconstruct(source, "matched")
        panel, x, lead, train, w, mm, y = fit.load(data, panel, source)
    for name, digest in (("patches", fit.PATCH), ("patch_eval", fit.PATCH_EVAL)):
        if checksum(root / (name + ".npz")) != digest:
            raise ValueError("Changed radar inputs")
    with np.load(root / "patches.npz") as archive:
        np.testing.assert_array_equal(archive["issue"][: len(data["issue"])], data["issue"])
        i, j = np.where(data["train"] | data["validation"])
        history = fit.summarize(archive["features"][i, j])
    with np.load(root / "patch_eval.npz") as data:
        np.testing.assert_array_equal(data["issue"], panel["issue"])
        matched = fit.summarize(data["patches"].reshape(-1, 25, 25, 15))
    design = np.column_stack([fit.features(x, lead), np.vstack([history, matched])])
    return panel, design, lead[: len(train)], train, w, mm, y - 1


def conversion(idx, mean, peak, w):
    counts = np.full((4, 4), 0.5)
    np.add.at(counts, (mean[idx], peak[idx]), w[idx])
    return counts / counts.sum(1, keepdims=True)


def mix(v7, wet, schedule):
    a = np.array(SCHEDULES[schedule])[None, :, None]
    result = v7.copy()
    result[:, 1:, 1:] = (1 - a) * v7[:, 1:, 1:] + a * (1 - v7[:, 1:, :1]) * wet
    return result


def subsets(all_rows, center, lead):
    rng = np.random.default_rng(81)
    for _ in range(50):
        yield np.sort(
            np.concatenate(
                [
                    rng.choice(all_rows[lead[all_rows] == h], (lead[center] == h).sum(), replace=False)
                    for h in range(3)
                ]
            )
        )


def frequency(y, idx, w):
    counts = np.bincount(y[idx], weights=w[idx], minlength=4)
    return counts / counts.sum()


def fit_forecasts(root, out):
    panel, design, lead, train, w, mm, peak = dataset(root)
    mean = np.digitize(mm.mean(1), fit.RATE_THRESHOLDS)
    all_rows = np.flatnonzero(train & (peak >= 0))
    center = np.flatnonzero(train & (mm[:, 2] > 0))
    n = 3 * len(panel["issue"])
    indices = dict(all=all_rows, center=center)
    tables = {k: conversion(idx, mean, peak, w) for k, idx in indices.items()}
    info = dict()
    for k, idx in indices.items():
        info[k] = dict(
            n=len(idx),
            by_lead=np.bincount(lead[idx]).tolist(),
            peak=np.bincount(peak[idx]).tolist(),
            mean=np.bincount(mean[idx]).tolist(),
            prior=frequency(peak, idx, w).tolist(),
            table=tables[k].tolist(),
        )
    past, _, _ = radar.forecasts(panel)
    v7 = past["total_center"]
    control = v7.copy()
    control[:, 1] = past["v7_projected"][:, 1]
    bars = dict(v7=v7, radar=control, midpoint=past["half"], pr68=past["half_near"])
    random = {}
    development = {}
    for target, labels, mapper in (("mean", mean, tables["all"]), ("peak", peak, np.eye(4))):
        settings = dict(all=(all_rows, w), center=(center, w))
        for level in (25, 50, 75):
            settings[f"soft{level}"] = all_rows, w * np.where(mm[:, 2] > 0, 1.0, level / 100)
        for key, (idx, weights) in settings.items():
            columns, scale, model, raw = fit.logistic(design, idx, labels, weights, n)
            wet = raw @ mapper
            for schedule in SCHEDULES:
                bars[f"{key}_{target}_{schedule}"] = mix(v7, wet, schedule)
                if target == "mean" and key in POOLS:
                    bars[f"{key}_remap_{schedule}"] = mix(v7, raw @ tables["center"], schedule)
            dev = np.flatnonzero(~train & (peak >= 0))
            z = scale.transform(design[:, columns]).clip(-6, 6)
            p = model.predict_proba(z[dev]) @ mapper
            loss = ((p.cumsum(1)[:, :3] - (peak[dev, None] <= np.arange(3))) ** 2).mean(1)
            development[f"{key}_{target}"] = float(np.average(loss, weights=w[dev]))
            if key == "all":
                # Keep both scaling and effective penalty fixed when rows are removed.
                fixed = LogisticRegression(C=0.05, max_iter=1000, tol=1e-7)
                fixed.fit(
                    z[center], labels[center], sample_weight=w[center] / w[center].sum() * len(all_rows)
                )
                prediction = fixed.predict_proba(z[-n:]).reshape(-1, 3, 4) @ mapper
                shifted = raw * frequency(labels, center, w) / frequency(labels, all_rows, w)
                prior = (shifted / shifted.sum(-1, keepdims=True)) @ mapper
                for s in ("through", "taper"):
                    bars[f"fixed_{target}_{s}"] = mix(v7, prediction, s)
                    bars[f"prior_{target}_{s}"] = mix(v7, prior, s)
        random[target] = np.stack(
            [fit.logistic(design, idx, labels, w, n)[-1] @ mapper for idx in subsets(all_rows, center, lead)]
        )
    for name, bar in bars.items():
        np.testing.assert_array_equal(bar[:, 0], v7[:, 0], err_msg=name)
        np.testing.assert_array_equal(bar[:, :, 0], v7[:, :, 0], err_msg=name)
        np.testing.assert_allclose(bar.sum(-1), 1, rtol=0, atol=1e-12)
    np.savez(out / "forecasts.npz", **bars)
    np.savez(out / "subsets.npz", **random)
    save(out / "training.json", dict(eligibility=info, dev_wet_rps=development, dev_wet_n=len(dev)))


if __name__ == "__main__":
    with run_output(Path(sys.argv[2])) as destination:
        fit_forecasts(Path(sys.argv[1]), destination)
