"""Rebuild location-specific radar features from verified historical scan quartets."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from scipy.special import softmax

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [
    str(ROOT / "serving"),
    str(ROOT / "research/coast-benchmark"),
    str(ROOT / "research/coast-transfer"),
]
from coast_spatial import frozen, motion_kernel
from score import CONTENT_SHA256, LEADS, Benchmark, require_target

with redirect_stdout(sys.stderr):
    import grid

PIXELS = ((461, 463), (469, 473), (472, 450), (464, 459), (466, 459), (467, 457), (466, 448))
NAMES = (
    "growth",
    "rank",
    "persistence",
    "latest_rank",
    "rank_trend",
    "speed",
    "growth_iso",
    "growth_motion",
    "refit",
    "refit_iso",
    "refit_motion",
    "vx",
    "vy",
    "live",
    "peak",
    "rank_motion",
)
ORIGIN = np.array(grid.live.CENTER) - grid.live.HALF_SCORE + 2
WIDTH = 2 * grid.live.HALF_SCORE - 4
AXIS = np.arange(-12, 13)
SQUARED = AXIS[:, None] ** 2 + AXIS[None, :] ** 2
KERNEL = np.exp(-0.5 * SQUARED / np.square([1, 2.5, 4, 7])[:, None, None])
KERNEL /= KERNEL.sum(axis=(1, 2), keepdims=True)


@lru_cache(maxsize=1)
def parameters():
    fit = frozen(
        "58-future/results.json", "c9976d1f41daa9aacb175d159deae913ed2af9c0be973b009bf8e160f4e8092f"
    )
    require_target(fit)
    grid.nowcast.coefficients()
    from calibration import horizon_models
    return fit, horizon_models()


def refitted(growth, rank, persistence, local):
    fit, _ = parameters()
    now, shares = grid.nowcast.predict(growth[0], rank[0], persistence[0], *local)
    design = grid.nowcast.features(growth, rank, persistence)
    wet = [now]
    for j, h in enumerate(LEADS, 1):
        spec = fit["leads"][str(h)]
        choice = spec["choice"]
        x = {
            "coverage": design[j, ..., :2],
            "echo": design[j],
            "echo_local": np.concatenate((design[j], design[0, ..., 1:]), axis=-1),
        }[choice]
        wet.append(1 - softmax(x @ np.asarray(spec["coefficients"][choice]), axis=-1)[..., 0])
    return np.stack(wet), shares


def patches(field):
    # Reflect the serving boundary before averaging. Zero padding introduces dry evidence.
    padded = np.pad(field, ((0, 0), (12, 12), (12, 12)), mode="reflect")
    return np.lib.stride_tricks.sliding_window_view(padded, (25, 25), axis=(1, 2))


def averages(fields, motion, y, x):
    kernels = np.broadcast_to(KERNEL, (len(y), *KERNEL.shape)).copy()
    kernels[:, 1:] = motion_kernel(motion[:, 1:])
    vx, vy = motion[:, 0].T * 0.5
    dot = AXIS * vx[:, None, None] + AXIS[:, None] * vy[:, None, None]
    now = np.exp(-0.5 * (SQUARED - dot**2 / (1 + vx**2 + vy**2)[:, None, None]))
    kernels[:, 0] = now / now.sum(axis=(1, 2), keepdims=True)
    out = []
    for window in fields:
        tile = window[:, y, x].swapaxes(0, 1)
        for weights in (KERNEL, kernels):
            out.append(np.ascontiguousarray(tile * weights).sum(axis=(-2, -1)))
    return np.stack(out, axis=-1)


def extract(frames, pixels, *, extra_steps=0):
    """Return features, regional class probabilities and xy velocity at absolute IMS pixels."""
    pixels = np.asarray(pixels)
    if (
        type(extra_steps) is not int
        or extra_steps not in range(4)
        or len(frames) != 4
        or pixels.ndim != 2
        or pixels.shape[1] != 2
        or not len(pixels)
        or not np.issubdtype(pixels.dtype, np.integer)
        or not ((pixels >= ORIGIN) & (pixels < ORIGIN + WIDTH)).all()
    ):
        raise ValueError("Expected four scans and in-coverage integer pixel pairs")
    x, y = (pixels.astype(int) - ORIGIN).T
    size = int(grid.GRID[0] + grid.GRID[-1] + 1)
    for mask, strength in frames:
        if (
            mask.shape != (size, size)
            or strength.shape != mask.shape
            or not ((mask == 0) | (mask == 1)).all()
            or not ((strength >= 0) & (strength <= 16)).all()
            or not np.array_equal(mask, strength > 0)
        ):
            raise ValueError("Invalid decoded IMS radar frame")
    grid.live.cv2.setNumThreads(1)
    if any(mask.any() for mask, _ in frames[-2:]):
        raw = grid.live.features(frames, tuple(k + extra_steps for k in (2, 5, 8, 14)))
    else:
        raw = {
            k: np.zeros((4, WIDTH + 4, WIDTH + 4))
            for k in ("combined", "rank", "persistence", "vx", "vy", "live")
        }
    growth, rank, persistence = [
        raw[k][:, 2:-2, 2:-2].astype(float) for k in ("combined", "rank", "persistence")
    ]
    cells = np.ix_(grid.GRID[2:-2], grid.GRID[2:-2])
    local = [
        grid.live.cv2.blur(frame[1], (3, 3))[cells].astype(float) for frame in frames[-1:-3:-1]
    ]
    wet, shares = refitted(growth, rank, persistence, local)
    windows = [patches(a) for a in (growth, wet, rank)]
    vx, vy, live = [raw[k][:, y + 2, x + 2].T.astype(float) for k in ("vx", "vy", "live")]
    motion = np.stack((vx, vy), axis=-1)
    avg = np.concatenate(
        [
            averages(windows, motion[i : i + 64], y[i : i + 64], x[i : i + 64])
            for i in range(0, len(y), 64)
        ]
    )
    peak = np.lib.stride_tricks.sliding_window_view(raw["combined"], (5, 5), axis=(1, 2))
    latest, prev = [np.broadcast_to(a[y, x, None], vx.shape) for a in local]
    X = np.stack(
        (
            growth[:, y, x].T,
            rank[:, y, x].T,
            persistence[:, y, x].T,
            latest,
            latest - prev,
            np.hypot(vx, vy),
            avg[..., 0],
            avg[..., 1],
            wet[:, y, x].T,
            avg[..., 2],
            avg[..., 3],
            vx,
            vy,
            live,
            peak[:, y, x].max(axis=(-1, -2)).T,
            avg[..., 5],
        ),
        axis=-1,
    )
    p = np.empty((len(y), 4, 5))
    q = avg[:, 0, 2]
    p[:, 0, 0] = 1 - q
    p[:, 0, 1:] = q[:, None] * shares[y, x]
    _, models = parameters()
    for j, h in enumerate(LEADS, 1):
        coeff, mix = models[h]
        q = grid.live.compare.study.prior.growth_probability(growth[j, y, x], coeff)
        p[:, j, 0] = 1 - q
        p[:, j, 1:] = q[:, None] * mix
    if not (
        np.isfinite(X).all()
        and ((p >= 0) & (p <= 1)).all()
        and np.allclose(p.sum(axis=-1), 1, atol=1e-12, rtol=0)
    ):
        raise ValueError("Invalid radar features or forecast")
    return X, p, motion


@lru_cache(maxsize=1)
def benchmark(directory):
    return Benchmark(directory)


@lru_cache(maxsize=12)
def frame(path):
    return grid.live.image_fields(path)


def epoch(stamp):
    dt = datetime.fromisoformat(stamp)
    if dt.utcoffset() is None or dt.second or dt.microsecond or dt.minute % 5:
        raise ValueError("Expected an absolute five-minute timestamp")
    return int(dt.timestamp())


def check_times(packet, issue):
    times = [epoch(t) for t in packet["radar_observed_utc"]]
    if (
        epoch(packet["issue_utc"]) != issue
        or len(packet["radar"]) != 4
        or times != [issue - 60 * age for age in (25, 20, 15, 10)]
    ):
        raise ValueError("Wrong radar issue or time")


def project(job):
    directory, issue, name = job
    bench = benchmark(directory)
    with gzip.open(bench.verified(name)) as stream:
        packet = json.load(stream)
    check_times(packet, issue)
    frames = [frame(bench.verified(path)) for path in packet["radar"]]
    X, probs, motion = extract(frames, PIXELS)
    np.testing.assert_allclose(
        X[0, 1:][:, [NAMES.index(k) for k in ("growth", "live", "peak")]],
        packet["radar_projection"],
        rtol=0,
        atol=1e-6,
    )
    return X, probs, motion


def run(directory, destination):
    bench = benchmark(directory)
    issues = {}
    for split in ("train", "eval"):
        with gzip.open(bench.verified(split + ".csv.gz"), "rt") as stream:
            for row in csv.DictReader(stream):
                t = epoch(row["issue_utc"])
                if issues.setdefault(t, row["snapshot"]) != row["snapshot"]:
                    raise ValueError("Inconsistent snapshot")
    jobs = [(directory, t, name) for t, name in sorted(issues.items())]
    with ProcessPoolExecutor(max_workers=6) as pool:
        results = []
        for i, result in enumerate(pool.map(project, jobs, chunksize=12), 1):
            results.append(result)
            if i % 120 == 0:
                print(i, len(jobs), file=sys.stderr, flush=True)
    X, p, motion = [np.stack(values) for values in zip(*results, strict=True)]
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, prefix="radar-", delete=False) as tmp:
        path = Path(tmp.name)
        try:
            np.savez(
                tmp,
                issue=sorted(issues),
                pixels=PIXELS,
                X=X,
                names=NAMES,
                probs=p,
                motion=motion,
                benchmark=CONTENT_SHA256,
            )
            tmp.flush()
            path.replace(destination)
        finally:
            path.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.data, args.output)
