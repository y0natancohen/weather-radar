"""Materialize private radar inputs separately from future targets."""

import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from learned import HERE, REF, STEPS, features

OUT = HERE.parents[1] / ".radar-week/63"


def digest(b):
    return hashlib.sha256(b).hexdigest()


def schedule(root, block):
    raw = (root / "index.json").read_bytes()
    inv = json.loads((REF / "inventory.json").read_bytes())
    keys = json.loads((root / "splits.json").read_bytes())[block]
    if (
        digest(raw) != inv["source"]["index"]
        or digest(json.dumps(keys, sort_keys=True).encode()) != inv[block]["digest"]
    ):
        raise ValueError("Changed radar inventory")
    index = json.loads(raw)
    if block == "development":
        keys = {k: v for k, v in keys.items() if index[k]["t"] % 20 == 0}
    return keys, index


def init(root, block):
    global archive, minutes
    archive = root / "decoded"
    minutes = {v["t"]: v["sha"] for v in schedule(root, block)[1].values() if "t" in v}
    cv2.setNumThreads(1)


@lru_cache(64)
def read(t):
    a = np.fromfile(archive / (minutes[t] + ".bin"), np.uint8).reshape(328, 328)
    if a.max() > 16:
        raise ValueError("Invalid rank")
    return (a > 0).astype(np.uint8), a.astype(np.float32)


def save(job):
    dest, keys, times = job
    path = dest / (keys[0] + ".npz")
    x = np.stack([features([read(t + dt) for dt in (-15, -10, -5, 0)]) for t in times])
    sha = digest(x.tobytes())
    y = np.full(x.shape[:-1], 255, np.uint8)
    for i, t in enumerate(times):
        for j, h in enumerate(STEPS):
            if t + 5 * h in minutes:
                y[i, j] = read(t + 5 * h)[1][123:205, 123:205]
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, keys=keys, x=x, y=y, sha=sha)
    tmp.replace(path)
    return len(keys)


def prepare(root, block, workers):
    keys, index = schedule(root, block)
    dest = OUT / block
    dest.mkdir(parents=True, exist_ok=True)
    names = list(keys)
    jobs = []
    for i in range(0, len(names), 64):
        group = names[i : i + 64]
        jobs.append((dest, group, [index[k]["t"] for k in group]))
    count = 0
    with ProcessPoolExecutor(workers, initializer=init, initargs=(root, block)) as pool:
        for n in pool.map(save, jobs):
            count += n
            if count % 640 == 0 or count == len(keys):
                print(block, count, flush=True)


def load(job):
    block, keys, valid = job
    with np.load(OUT / block / (keys[0] + ".npz")) as a:
        if a["keys"].tolist() != keys:
            raise ValueError("Unexpected issue keys")
        x, y = a["x"], a["y"]
        if (
            digest(x.tobytes()) != str(a["sha"])
            or not np.all(y[~valid] == 255)
            or not np.all(y[valid] <= 16)
        ):
            raise ValueError("Invalid inputs or missing truth")
        return x, y


def jobs_for(names, index, block):
    times = {r["t"] for r in index.values() if "t" in r}
    valid = np.array(
        [[index[k]["t"] + step * 5 in times for step in STEPS] for k in names]
    )
    jobs = [
        (block, names[i : i + 64], valid[i : i + 64]) for i in range(0, len(names), 64)
    ]
    return jobs, valid


def shards(root, block):
    keys, index = schedule(root, block)
    jobs, _ = jobs_for(list(keys), index, block)
    for job in jobs:
        yield job[1], *load(job)


if __name__ == "__main__":
    for block in sys.argv[3:]:
        prepare(Path(sys.argv[1]), block, int(sys.argv[2]))
