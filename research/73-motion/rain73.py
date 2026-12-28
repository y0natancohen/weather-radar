"""Fit the same lead-aware rain learner to each set of radar inputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax

HERE = Path(__file__).resolve().parent
PREV = HERE.parent / "72-five-minute"
sys.path.insert(0, str(PREV))
import spatial72 as s

CUTOFF = int(np.datetime64("2025-04-02", "s").astype(int))
STEPS = s.LEADS // 5
ARMS = {
    "matched72": ("rank", "mask"),
    "stationary": ("combined", "stationary"),
    "rankwarp": ("combined", "rank_warped"),
    "rank": ("combined", "rank"),
    "mask": ("combined", "mask"),
}
FACTORIAL = {}
for dual in ("", "frozen", "dense"):
    for warp in (False, True):
        for flow in (False, True):
            keys = ["combined"]
            if flow:
                keys += ["rank", "mask"]
            if warp:
                keys.append("warped")
            if dual:
                keys.append(dual)
            name = "_".join(
                ["champ"]
                + ["flow" if k == "rank" else k for k in keys[1:] if k != "mask"]
            )
            ARMS[name] = tuple(keys)
            FACTORIAL[name] = (flow, warp, dual or "none")


def digest(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def reference(path):
    ref = json.loads((PREV / "regional-manifest.json").read_text())["sha256"]
    for file in ("regional.npz", "spatial.npz", "trajectories.npz"):
        if digest(path / file) != ref[file]:
            raise ValueError(f"Unexpected Phase 72 bank {file}")
    tracker = json.loads(
        (HERE.parent / "62-radar-tracking/tracker_champion.json").read_bytes()
    )
    if tracker["champion"] != "combined":
        raise ValueError("Registered tracker has changed")
    with np.load(path / "regional.npz") as f:
        return dict(f)


def context(data, patches):
    if digest(patches) != s.PATCH:
        raise ValueError("Unexpected Phase 63 patches")
    times = data["issue"] // 60
    with np.load(patches) as bank:
        raw = bank["issue"]
        # The station rows appended to the bank overlap the regional schedule.
        start_station = np.flatnonzero(np.diff(raw) <= 0)[0] + 1
        idx = np.searchsorted(raw[:start_station], times)
        np.testing.assert_array_equal(raw[idx], times)
        patch = s.neural.context(patches, raw)[idx]
    x = data["x"]
    return s.design(x[:, :23], x[:, 23:].reshape(len(times), 3, 3, 4), patch)


def train_data(d):
    train = (d["split"] == 0) & (d["issue"] >= CUTOFF)
    if (
        train.sum() != 4504
        or d["issue"][train][-1] + 87 * 60 >= d["issue"][d["split"] == 1][0]
    ):
        raise ValueError("Incorrect common training window")
    return {**d, "split": np.where(train, 0, -1)}


def features(root, data, wanted):
    fields = {}
    times = data["issue"]
    if wanted.intersection(("mask", "rank")):
        with np.load(root.parent / "72/trajectories.npz") as bank:
            stamps = bank["issue"] * 60
            idx = np.searchsorted(stamps, times)
            np.testing.assert_array_equal(stamps[idx], times)
            motion = bank["motion"][idx]
            fields.update(rank=motion[:, :, 0], mask=motion[:, :, 1])
    for filename, names in (
        ("fields", {"combined", "stationary", "warped", "rank_warped"}),
        ("dual", {"dense", "frozen"}),
    ):
        if not wanted.intersection(names):
            continue
        with np.load(root / (filename + ".npz")) as bank:
            np.testing.assert_array_equal(bank["issue"], times)
            for key in names.intersection(wanted):
                fields[key] = bank[key]
    for key, a in fields.items():
        width = 2 if key in ("dense", "frozen") else 4
        if (
            a.shape != (len(times), 13, width)
            or not np.isfinite(a).all()
            or a.min() < 0
            or a.max() > 16.00001
        ):
            raise ValueError(f"Invalid field {key}")
        if (a if width == 2 else a[..., ::2]).max() > 1.00001:
            raise ValueError(f"Invalid coverage {key}")
    return fields


def estimate(a, train):
    rows, complete, y, w = s.training(train)
    matrix = a[rows][complete]
    mean = np.average(matrix, weights=w, axis=0)
    scale = np.sqrt(np.average((matrix - mean) ** 2, weights=w, axis=0)).clip(min=0.2)
    z = s.neural.standardize(a[rows], mean, scale)[complete]
    width = s.neural.WIDTH
    count = z.shape[1] * width + (width + z.shape[1]) * 4

    def member(seed):
        fit = minimize(
            s.neural.objective,
            np.random.default_rng(seed).normal(0, 0.1, count),
            args=(z, y, w),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": 4000, "ftol": 1e-7, "maxcor": 25},
        )
        if not fit.success:
            raise ValueError(f"Unconverged seed {seed}: {fit.message}")
        return fit.x

    with ThreadPoolExecutor(max_workers=3) as pool:
        params = np.stack(list(pool.map(member, s.neural.SEEDS)))
    return {"mean": mean, "scale": scale, "params": params}


def infer(a, fit):
    x = s.neural.standardize(a, fit["mean"], fit["scale"])
    z = x.reshape(-1, x.shape[-1])
    members = []
    for param in fit["params"]:
        logits = s.neural.forward(param, z, 4)[0]
        members.append(softmax(logits, axis=1)[:, [1, 3]].sum(1))
    return np.mean(members, axis=0).reshape(a.shape[:2])


def fit(root, patches, names, training_only):
    data = reference(root.parent / "72")
    train = train_data(data)
    ctx = context(data, patches)
    wanted = set().union(*(ARMS[name] for name in names))
    if training_only:
        end = int(np.flatnonzero(train["split"] == 0)[-1] + 1)
        fields = features(root, data, wanted.intersection(("rank", "mask")))
        with np.load(root / "part-fields.npz") as partial:
            np.testing.assert_array_equal(partial["issue"][:end], data["issue"][:end])
            fields.update(
                zip(
                    ("combined", "stationary", "warped", "rank_warped"),
                    partial["fields"][:end].transpose(1, 0, 2, 3),
                    strict=True,
                )
            )
        fields = {k: v[:end] for k, v in fields.items()}
        train = {k: v[:end] for k, v in train.items() if v.ndim}
        ctx = ctx[:end]
    else:
        fields = features(root, data, wanted)
    source = digest(Path(__file__))
    rows = train["split"] == 0
    for name in names:
        start = time.monotonic()
        a = np.concatenate(
            [ctx, *(np.sqrt(fields[k][:, STEPS]) for k in ARMS[name])], axis=-1
        )
        print("Start", name, a.shape, flush=True)
        inputs = hashlib.sha256(a[rows].tobytes()).hexdigest()
        model = root / (name + "-fit.npz")
        if model.exists():
            with np.load(model) as bank:
                if str(bank["source"]) != source or str(bank["inputs"]) != inputs:
                    raise ValueError(f"Changed fit version for {name}")
                weights = {k: bank[k] for k in ("mean", "scale", "params")}
        else:
            weights = estimate(a, train)
            tmp = model.with_suffix(".tmp.npz")
            np.savez(tmp, source=source, inputs=inputs, **weights)
            tmp.replace(model)
        if training_only:
            print("Fitted", name, round(time.monotonic() - start, 1), flush=True)
            continue
        prob = infer(a, weights)
        path = root / (name + ".npz")
        tmp = path.with_suffix(".tmp.npz")
        np.savez(
            tmp,
            issue=data["issue"],
            p=prob,
            inputs=hashlib.sha256(a.tobytes()).hexdigest(),
            source=digest(Path(__file__)),
            train=int((train["split"] == 0).sum()),
        )
        tmp.replace(path)
        print("Finished", name, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("patches", type=Path)
    parser.add_argument("arms", choices=list(ARMS), nargs="+")
    parser.add_argument("--training-only", action="store_true")
    args = parser.parse_args()
    fit(args.root, args.patches, args.arms, args.training_only)
