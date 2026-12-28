"""Phase 73 issue-time trajectories and multiscale radar inputs."""

from __future__ import annotations

import argparse
import hashlib
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import pairwise
from pathlib import Path

import cv2
import numpy as np

RESEARCH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RESEARCH / "72-five-minute"))
import spatial72 as s
from rain_study import learned
from spatial72 import STEPS, X, Y, t
from spatial72 import transport as tr

ANCHORS = (0, 3, 6, 12)
PATCH = np.s_[:, Y - 12 : Y + 13, X - 12 : X + 13]
NAMES = ("combined", "stationary", "warped", "rank_warped")


def features(frames, velocity=None, steps=STEPS):
    # Phase 63 fixes three output slots. Keep its channels and halo exactly
    # aligned while sharing both velocity fields across the denser time grid.
    if velocity is None:
        velocity = tr.flows(frames, ["rank", "lk"])
    mask, rank = frames[-1]
    result = np.zeros((len(steps), 82, 82, learned.CHANNELS), np.uint8)
    if not any(f[0].any() for f in frames):
        return result
    flow = velocity["rank"]
    halo = 24
    crop = np.s_[halo:-halo, halo:-halo]
    mask = mask.astype(np.float32)
    old = frames[0][0].astype(np.float32)
    rank = rank.astype(np.float32)

    def blur(a, sigma):
        return cv2.GaussianBlur(a, (0, 0), sigma)

    center = mask[123 - halo : 205 + halo, 123 - halo : 205 + halo]
    fine, coarse = blur(center, 4), blur(center, 10)
    for i, ((_, x, y), (_, u, v)) in enumerate(
        zip(
            tr.trajectory(flow, steps, halo),
            tr.trajectory(velocity["lk"], steps, halo),
            strict=True,
        )
    ):
        p = tr.sample(mask, x, y)
        r = tr.sample(rank, x, y)
        q = tr.sample(mask, u, v)
        prev = tr.sample(
            old, x - 3 * tr.sample(flow[0], x, y), y - 3 * tr.sample(flow[1], x, y)
        )
        channels = [
            p,
            r / 17,
            blur(p, 2),
            blur(p, 5),
            blur(p, 10),
            blur(r, 3) / 17,
            blur(r, 10) / 17,
            blur(q, 2),
            blur(q, 6),
            fine,
            coarse,
            blur(prev, 4),
            np.minimum(1, np.hypot(x - u, y - v) / 30),
            blur(q, 12),
            q,
        ]
        result[i] = np.rint(255 * np.stack([a[crop] for a in channels], axis=-1))
        result[i, :, :, 1] = np.floor(15 * r[crop])
    return result


def interpolate(combined, flow=None):
    values = np.stack(combined, axis=-1)
    if values.shape != (13, 82, 82, 2):
        raise ValueError("Expected combined fields at thirteen leads")
    clipped = np.zeros(values.shape[:3], dtype=bool)
    if flow is not None:
        coords = {}
        for sign in (-1, 1):
            for step, x, y in tr.trajectory(sign * flow, range(1, 6)):
                coords[sign * step] = (x - tr.GRID[0], y - tr.GRID[0])

    def at(anchor, target):
        if flow is None:
            return values[anchor]
        # Backtrace to an earlier field, or follow the same flow forward
        # to find the later field generated from this issue's scans.
        x, y = coords[target - anchor]
        clipped[target] |= (x < 0) | (x > 81) | (y < 0) | (y > 81)
        return tr.sample(values[anchor], x, y)

    output = values.copy()
    for left, right in pairwise(ANCHORS):
        for j in range(left + 1, right):
            w = (j - left) / (right - left)
            output[j] = (1 - w) * at(left, j) + w * at(right, j)
    return (output[..., 0], output[..., 1]), clipped


def project(paths):
    frames = [t.frame(p) for p in paths]
    velocity = tr.flows(frames, ["rank", "lk"])
    combined = tr.forecast(frames, velocity["lk"], STEPS, "combined")
    summaries, clips = [s.summarize(combined)], []
    for flow in (None, velocity["lk"], velocity["rank"]):
        blend, clipped = interpolate(combined, flow)
        summaries.append(s.summarize(blend))
        if flow is not None:
            clips.append(np.einsum("hyx,hyx->h", s.WEIGHT, clipped[PATCH]))
    return (
        np.stack(summaries),
        np.stack(clips),
        features(frames, velocity)[PATCH].copy(),
    )


def save_bank(target, **arrays):
    # Keep the previous checkpoint readable until all new arrays reach disk.
    scratch = target.parent / "part-fields.tmp"
    with scratch.open("wb") as stream:
        np.savez(stream, **arrays)
    scratch.replace(target)


def extract(panel_file, radar, regional, directory):
    if t.checksum(panel_file) != s.PANEL:
        raise ValueError("Unexpected regional input panel")
    with np.load(panel_file) as data:
        panel = dict(data)
    with np.load(regional) as data:
        issue = data["issue"]
    index = np.searchsorted(panel["issue"] * 60, issue)
    np.testing.assert_array_equal(panel["issue"][index] * 60, issue)
    if len(issue) != 11651 or (np.diff(issue) <= 0).any():
        raise ValueError("Expected the full Phase 72 issue schedule")
    jobs = s.inputs(radar, panel)
    patch_path = directory / "patches.npy"
    part = directory / "part-fields.npz"
    shape = (len(issue), 13, 25, 25, 15)
    fields = np.empty((len(issue), 4, 13, 4))
    edges = np.empty((len(issue), 2, 13))
    source = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    done = 0
    if part.exists():
        with np.load(part) as checkpoint:
            if checkpoint["source"].item() != source:
                raise ValueError("Changed extraction code. Use a fresh directory.")
            done = len(checkpoint["issue"])
            np.testing.assert_array_equal(issue[:done], checkpoint["issue"])
            fields[:done] = checkpoint["fields"]
            edges[:done] = checkpoint["edges"]
            patches = np.load(patch_path, mmap_mode="r+")
            if (
                patches.shape != shape
                or patches.dtype != np.uint8
                or hashlib.sha256(patches[:done]).hexdigest()
                != checkpoint["digest"].item()
            ):
                raise ValueError("Incomplete or changed patch checkpoint")
    else:
        patches = np.lib.format.open_memmap(
            patch_path, mode="w+", dtype=np.uint8, shape=shape
        )

    start = time.monotonic()
    print("Start", done, "of", len(issue), flush=True)
    paths = (jobs[j][1] for j in index[done:])
    with ProcessPoolExecutor(
        max_workers=8, initializer=cv2.setNumThreads, initargs=(1,)
    ) as pool:
        for i, (summary, boundary, patch) in enumerate(
            pool.map(project, paths, chunksize=16), done
        ):
            fields[i], edges[i], patches[i] = summary, boundary, patch
            n = i + 1
            if n % 512 == 0 or n == len(issue):
                patches.flush()
                digest = hashlib.sha256(patches[:n]).hexdigest()
                save_bank(
                    part,
                    issue=issue[:n],
                    fields=fields[:n],
                    edges=edges[:n],
                    source=source,
                    digest=digest,
                )
                print(
                    n,
                    "of",
                    len(issue),
                    "seconds",
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
    if not np.isfinite(fields).all() or (fields < 0).any():
        raise ValueError("Invalid projected fields")
    np.testing.assert_allclose(
        fields[:, 0, [3, 6, 12]], panel["tracks"][index, :, 1] ** 2, atol=1e-6, rtol=0
    )
    save_bank(
        directory / "fields.npz",
        issue=issue,
        edges=edges,
        digest=hashlib.sha256(patches).hexdigest(),
        **dict(zip(NAMES, fields.transpose(1, 0, 2, 3), strict=True)),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("panel", "radar", "regional", "directory"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    extract(args.panel, args.radar, args.regional, args.directory)
