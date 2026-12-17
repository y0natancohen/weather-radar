"""Shard-local forecast bank. Only open targets after hashing the full prediction."""

import argparse
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import cv2
import fields
import numpy as np
import transport as tr
from radar_run import OUT, locked_selection, signature

NAMES = (*tr.NAMES, "combined", "spread", "blur", "trend", "adaptive")
STEPS = tuple(range(1, 15))
LATTICE = tuple(a + 8 for a in fields.LATTICE)


def load_index():
    return {
        v["t"]: v
        for v in json.loads((OUT / "index.json").read_text()).values()
        if "t" in v
    }


def load_frame(t):
    sha = index()[t]["sha"]
    rank = np.fromfile(OUT / "decoded" / f"{sha}.bin", np.uint8).reshape(328, 328)
    return (rank > 0).astype(np.uint8), rank.astype(np.float32)


index = lru_cache(maxsize=1)(load_index)
read = lru_cache(maxsize=50)(load_frame)


def quartet(t):
    return [read(t + i) for i in (-15, -10, -5, 0)]


def predict(frames, names, steps):
    vectors = tr.flows(frames, {n if n in tr.NAMES else "lk" for n in names})
    for name in names:
        flow, variant = (
            (vectors[name], "pure") if name in vectors else (vectors["lk"], name)
        )
        support = []
        p, r = tr.forecast(frames, flow, steps, variant, support=support)
        flags = np.array(support).reshape(-1, len(steps)).sum(axis=0)
        yield p, r, flags


def issue(t, names, steps):
    frames = quartet(t)
    hashes = hashlib.sha256()
    bank = list(predict(frames, names, steps))
    for p, r, _ in bank:
        hashes.update(p)
        hashes.update(r)
    stats = np.full((len(names), len(steps), fields.SIZE), np.nan)
    obs = np.full((len(steps) + 1, 9), -1, np.int8)
    obs[0] = frames[-1][0][123:205, 123:205][LATTICE]
    lattice = np.stack([p[:, *LATTICE] >= 0.5 for p, _, _ in bank])
    for k, step in enumerate(steps):
        target = t + step * 5
        if target not in index():
            continue
        truth = read(target)[1][123:205, 123:205]
        obs[k + 1] = truth[LATTICE] > 0
        blank = None
        for i, (p, r, _) in enumerate(bank):
            if not p[k].any() and not r[k].any():
                if blank is None:
                    blank = fields.score(p[k], r[k], truth)
                stats[i, k] = blank
            else:
                stats[i, k] = fields.score(p[k], r[k], truth)
    return stats, obs, lattice, np.stack([s for _, _, s in bank]), hashes.hexdigest()


def shard(task):
    cv2.setNumThreads(1)
    folder, keys, times, names, steps, signature = task
    path = folder / f"{keys[0]}.npz"
    if path.exists():
        with np.load(path) as z:
            if str(z["signature"]) != signature or list(z["keys"]) != keys:
                raise ValueError(f"Stale shard {path.name}")
        return 0
    start = time.monotonic()
    result = [issue(t, names, steps) for t in times]
    stats, obs, lattice, flags, hashes = map(np.stack, zip(*result))
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(
            f,
            keys=keys,
            names=names,
            steps=steps,
            stats=stats,
            obs=obs,
            lattice=lattice,
            flags=flags,
            hashes=hashes,
            signature=signature,
        )
    tmp.replace(path)
    return time.monotonic() - start


def run(block, workers, smoke):
    from inventory import minute

    parts = json.loads((OUT / "splits.json").read_text())
    sign = locked_selection()["signature"] if "confirmation" in block else signature()
    tasks = []
    for b in block:
        folder = OUT / ("smoke" if smoke else b)
        folder.mkdir(exist_ok=True)
        keys = list(parts[b])
        if smoke:
            keys = keys[:: max(1, len(keys) // smoke)][:smoke]
        for i in range(0, len(keys), 64):
            chunk = keys[i : i + 64]
            tasks.append((folder, chunk, list(map(minute, chunk)), NAMES, STEPS, sign))
    if smoke:
        print(shard(tasks[0]))
        return
    start = time.monotonic()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, secs in enumerate(pool.map(shard, tasks)):
            print(
                i + 1,
                len(tasks),
                round(secs, 2),
                round(time.monotonic() - start, 2),
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "blocks", nargs="+", choices=["development", "selection", "confirmation"]
    )
    parser.add_argument("--workers", type=int, default=9)
    parser.add_argument("--smoke", type=int)
    args = parser.parse_args()
    run(args.blocks, args.workers, args.smoke)
