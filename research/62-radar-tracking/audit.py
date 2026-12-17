"""Recompute selected replay rows and exercise crash recovery on a private scratch shard."""

import json
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from inventory import minute
from radar_run import OUT, RESULTS
from replay import NAMES, STEPS, index, issue, quartet, shard
from report import dump
from transport import flows


def verify():
    cv2.setNumThreads(1)
    files = sorted((OUT / "selection").glob("*.npz"))
    if len(files) != 150:
        raise ValueError("Incomplete selection")
    rows = []
    for path in files[::15]:
        with np.load(path) as z:
            if tuple(z["names"]) != NAMES or tuple(z["steps"]) != STEPS:
                raise ValueError("Wrong study")
            valid = [
                i for i, key in enumerate(z["keys"]) if index()[minute(key)]["active"]
            ]
            i = valid[len(valid) // 2] if valid else 0
            rows.append(
                (str(z["keys"][i]), z["stats"][i], z["hashes"][i], str(z["signature"]))
            )
    identical = 0
    for key, stats, sha, _ in rows:
        results = issue(minute(key), NAMES, STEPS)
        np.testing.assert_allclose(
            results[0], stats, rtol=1e-12, atol=1e-12, equal_nan=True
        )
        if sha != results[-1]:
            raise ValueError("Different forecast hash")
        identical += 1
    with TemporaryDirectory(dir=OUT) as folder:
        key, stats, sha, signature = rows[0]
        task = (Path(folder), [key], [minute(key)], NAMES, STEPS, signature)
        (Path(folder) / f"{key}.tmp").write_bytes(b"truncated")
        shard(task)
        with np.load(Path(folder) / f"{key}.npz") as z:
            if z["hashes"][0] != sha:
                raise ValueError("Interrupted shard mismatch")
        if shard(task) != 0:
            raise ValueError("Expected resume to reuse identical shard")
        try:
            shard((*task[:-1], "other"))
        except ValueError as exc:
            if "Stale shard" not in str(exc):
                raise
        else:
            raise AssertionError("Reused stale shard")
    selection = list(json.loads((OUT / "splits.json").read_text())["selection"])
    keys = np.random.default_rng(62).choice(selection, 100, replace=False)
    speed = {n: [] for n in NAMES[:7]}
    costs = []
    for key in keys:
        history = quartet(minute(key))
        start = time.perf_counter()
        fields = flows(history)
        costs.append(time.perf_counter() - start)
        for n, v in fields.items():
            if not np.isfinite(v).all():
                raise ValueError("Nonfinite vector")
            speed[n].append([not v.any(), (abs(v) >= 10).any()])
    return {
        "repeated_identical": identical,
        "resumed": True,
        "stale_rejected": True,
        "timing_sample": len(keys),
        "seven_flows_ms_p50_p90": (np.percentile(costs, [50, 90]) * 1000).tolist(),
        "counts": {
            k: {
                "stationary": int(np.sum(v, axis=0)[0]),
                "at_limit": int(np.sum(v, axis=0)[1]),
            }
            for k, v in speed.items()
        },
    }


if __name__ == "__main__":
    dump(RESULTS / "audit.json", verify())
