"""Compare a learned radar timeline against explicit five-minute trajectories."""

from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax

RESEARCH = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(RESEARCH / name)
    for name in ("62-radar-tracking", "63-learned-radar", "65-transitions")
]
import neural
import transport
from rain_study import X, Y, t

PANEL = "d972fb40c94a8d067b096970aa3fca544319a087e1e0736679d6b559144872d9"
PATCH = "0bf3468b1dd5cf45a5b8d0eff8e2be4ff13c5649c3ac00784326fc4215aa24c4"
SCANS = "9f90507d62664e48d12eff2003ba13fc8f43dd37e1ec40c897877ca1e72b377d"
LEADS = np.array([5, 10, 20, 25, 35, 40, 45, 50, 55])
STEPS = tuple(range(2, 15))
AXIS = np.arange(-12, 13)
WIDTH = np.arange(2, 15)[:, None, None] / 2
WEIGHT = np.exp(-0.5 * (AXIS[:, None] ** 2 + AXIS**2) / WIDTH**2)
WEIGHT /= WEIGHT.sum(axis=(1, 2), keepdims=True)


def received_image(ledger, issue, age):
    revisions = ledger["radar"][str((issue - age) * 60)]
    available = [d for received, d in revisions if received <= issue * 60]
    if not available:
        raise ValueError("Required scan arrived after issue")
    digest = available[-1]
    raw = base64.b64decode(ledger["images"][digest], validate=True)
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("Changed receipt scan")
    return raw


def inputs(folder, panel):
    manifest = json.loads((folder / "manifest.json").read_bytes())
    with gzip.open(folder / "recent.gz") as stream:
        ledger = json.load(stream)
    jobs = []
    for issue, actual in zip(panel["issue"], panel["receipt"], strict=True):
        quartet = [
            received_image(ledger, issue, age)
            if actual
            else manifest[t.live.scan_stamp(issue - age)]
            for age in t.live.OFFSETS
        ]
        jobs.append((issue, quartet))
    if t.fingerprint(jobs) != SCANS:
        raise ValueError("Unpaired radar scans")
    return jobs


def summarize(forecast):
    fields = np.stack(forecast, axis=-1)
    patch = fields[:, Y - 12 : Y + 13, X - 12 : X + 13]
    local = np.einsum("hyx,hyxf->hf", WEIGHT, patch)
    return np.column_stack([fields[:, Y, X], local])


def project(paths):
    frames = [t.frame(path) for path in paths]
    flows = transport.flows(frames, ["rank", "lk"])
    return np.stack(
        [
            summarize(transport.forecast(frames, flows[k], STEPS))
            for k in ("rank", "lk")
        ],
        axis=1,
    )


def extract(folder, panel, destination):
    jobs = inputs(folder, panel)
    with ProcessPoolExecutor(
        max_workers=9, initializer=t.live.cv2.setNumThreads, initargs=(1,)
    ) as pool:
        batch = pool.map(project, (paths for _, paths in jobs), chunksize=16)
        rows = []
        for i, result in enumerate(batch):
            if i % 512 == 0:
                print(f"Projected {i} of {len(jobs)}", flush=True)
            rows.append(result)
    motion = np.stack(rows)
    check_motion(panel, motion)
    np.savez(destination, issue=panel["issue"], motion=motion, scans=SCANS)


def check_motion(panel, motion):
    if (
        motion.shape != (len(panel["issue"]), 13, 2, 4)
        or not np.isfinite(motion).all()
        or (motion < 0).any()
        or (motion[..., ::2] > 1 + 1e-12).any()
        or (motion[..., 1::2] > 16 + 1e-12).any()
    ):
        raise ValueError("Invalid flow bank")
    np.testing.assert_allclose(
        motion[:, [3, 6, 12], 0], panel["tracks"][:, :, 0] ** 2, rtol=0, atol=1e-6
    )


def interpolate(bank, minutes):
    offsets = np.maximum(LEADS, minutes[0])
    right = np.searchsorted(minutes, offsets, side="right")
    start = right - 1
    w = (offsets - minutes[start]) / (minutes[right] - minutes[start])
    return bank[:, start] + w[None, :, None] * (bank[:, right] - bank[:, start])


def context(panel, patches, index):
    if t.checksum(patches) != PATCH:
        raise ValueError("Changed Phase 63 patches")
    with np.load(patches) as bank:
        np.testing.assert_array_equal(bank["issue"][index], panel["issue"][index])
        summary = neural.context(patches, bank["issue"])[index]
    return design(panel["x"][index], panel["tracks"][index], summary)


def design(x, tracks, summary):
    n = len(x)
    anchors = np.array([0, 15, 30, 60])
    patch = neural.features(x, tracks, "nn_context", summary)
    static = np.broadcast_to(patch[:, :1, 3:8], (n, len(LEADS), 5))
    # The area, patch and motion terms start at +15. Keep the nearest context
    # there for +5 and +10, while interpolating the point features from Now.
    points = interpolate(x[:, :12].reshape(n, 4, 3), anchors)
    other = interpolate(patch[:, :, 11:], anchors[1:])
    lead = np.broadcast_to((LEADS / 60)[None, :, None], (n, len(LEADS), 1))
    return np.concatenate([lead, static, points, other], axis=2)


def training(regional):
    labels = regional["label"]
    if (
        labels.shape != (len(regional["issue"]), 13)
        or not np.isin(labels, range(-1, 5)).all()
    ):
        raise ValueError("Expected 13 centered rain classes or missing indicators")
    rows = regional["split"] == 0
    if (
        not rows.any()
        or not t.replay.splits(regional["issue"][rows] // 60, 60)[0].all()
    ):
        raise ValueError("Training crosses the 2026 boundary or is empty")
    weight = regional["weight"][rows]
    if not np.isfinite(weight).all() or (weight <= 0).any():
        raise ValueError("Invalid training weights")
    now, later = labels[rows, :1], labels[rows][:, LEADS // 5]
    complete = (now >= 0) & (later >= 0)
    if not complete.any(axis=0).all():
        raise ValueError("No training examples at one or more leads")
    transition = 2 * (now > 0) + (later > 0)
    y = np.eye(4)[transition[complete]]
    weights = np.broadcast_to(weight[:, None], complete.shape)[complete] / len(LEADS)
    return rows, complete, y, weights


def fit_predict(features, regional):
    rows, complete, y, weights = training(regional)
    if not np.isfinite(features).all():
        raise ValueError("Non-finite spatial predictors")
    train = features[rows][complete]
    mean = np.average(train, weights=weights, axis=0)
    scale = np.sqrt(np.average((train - mean) ** 2, weights=weights, axis=0)).clip(
        min=0.2
    )
    z = neural.standardize(features, mean, scale)
    x = z[rows][complete]
    size = neural.WIDTH * x.shape[1] + (neural.WIDTH + x.shape[1]) * 4
    print("Training transitions", y.sum(axis=0), "width", x.shape[1], flush=True)

    def train_member(seed):
        opt = minimize(
            neural.objective,
            np.random.default_rng(seed).normal(0, 0.1, size),
            args=(x, y, weights),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": 4000, "ftol": 1e-7, "maxcor": 25},
        )
        if not opt.success:
            raise RuntimeError(opt.message)
        scores, _, _ = neural.forward(opt.x, z.reshape(-1, z.shape[-1]), 4)
        p = softmax(scores, axis=1)[:, [1, 3]].sum(axis=1)
        print("Seed", seed, "iterations", opt.nit, flush=True)
        return p.reshape(z.shape[:2])

    with ThreadPoolExecutor(max_workers=len(neural.SEEDS)) as pool:
        result = np.mean(list(pool.map(train_member, neural.SEEDS)), axis=0)
    if not ((result >= 0) & (result <= 1)).all():
        raise ValueError("Invalid spatial forecast")
    return result


def fit(panel, trajectories, patches, regional, output):
    t.require_target(regional)
    issue = regional["issue"]
    if (np.diff(issue) <= 0).any():
        raise ValueError("Duplicate or unsorted issue stamps")
    index = np.searchsorted(panel["issue"] * 60, issue)
    np.testing.assert_array_equal(panel["issue"][index] * 60, issue)
    np.testing.assert_array_equal(panel["weights"][index], regional["weight"])
    features = context(panel, patches, index)
    dense = add_motion(features, panel, trajectories, index)
    np.savez(
        output,
        issue=issue,
        spatial_context=fit_predict(features, regional),
        spatial_flow=fit_predict(dense, regional),
    )


def add_motion(features, panel, trajectories, index):
    with np.load(trajectories) as bank:
        if bank["scans"].item() != SCANS:
            raise ValueError("Changed scans")
        np.testing.assert_array_equal(bank["issue"], panel["issue"])
        motion = bank["motion"]
    check_motion(panel, motion)
    projected = np.sqrt(motion[index][:, LEADS // 5]).reshape(len(index), len(LEADS), 8)
    return np.concatenate([features, projected], axis=2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path)
    parser.add_argument("trajectories", type=Path)
    operation = parser.add_mutually_exclusive_group(required=True)
    operation.add_argument("--extract", type=Path)
    operation.add_argument(
        "--fit", type=Path, nargs=3, metavar=("PATCHES", "REGIONAL", "OUTPUT")
    )
    args = parser.parse_args()
    if t.checksum(args.panel) != PANEL:
        raise ValueError("Changed Phase 65 panel")
    with np.load(args.panel) as bank:
        panel = dict(bank)
    if args.extract:
        extract(args.extract, panel, args.trajectories)
    else:
        patches, regional, output = args.fit
        with np.load(regional) as data:
            fit(panel, args.trajectories, patches, dict(data), output)


if __name__ == "__main__":
    main()
