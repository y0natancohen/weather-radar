"""Project the frozen matched schedule using the same timely scans as Phase 72."""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic

import numpy as np

PREV = Path(__file__).resolve().parents[1] / "72-five-minute"
sys.path.insert(0, str(PREV))
import coast72 as c

from research.rain_target import require_target
from serving import timeline_motion as motion


def scans(v2, recent, latest, panel):
    frozen = c.Scorer(v2)
    schedule = [
        (int(datetime.fromisoformat(t).timestamp()), paths)
        for t, paths in c.jobs(frozen.benchmark)
    ]
    report = c.release.read(c.release.HERE / "decision.json")
    early = c.read_ledger(recent, c.EARLY)
    late = c.read_ledger(latest, report["latest"]["source"])
    radar = {int(t): rows for t, rows in early["radar"].items()}
    for t, r, key in late["radar"]:
        if radar.setdefault(t, [[r, key]]) != [[r, key]]:
            raise ValueError("Conflicting radar exports")
    images = early["images"] | late["images"]
    schedule.extend(
        (t, c.frames_as_of(t, radar, images)) for t in panel["issue"][panel["receipt"]]
    )
    np.testing.assert_array_equal([t for t, _ in schedule], panel["issue"])
    return schedule


def replay(job):
    stamp, paths = job
    start = monotonic()
    grid = c.grid.build_grid(
        datetime.fromtimestamp(stamp, UTC), [c.decode(p) for p in paths]
    )
    x, y = c.release.predictor.station_cell(grid["grid"])
    values = [grid["motion"][str(h)][y][x] for h in motion.LEADS]
    return values, grid["leads"][0]["wet_probability"][y][x], monotonic() - start


def run(bank, v2, recent, latest, output, workers):
    ref = json.loads((PREV / "coast-manifest.json").read_text())["sha256"]
    if c.checksum(bank / "coast.npz") != ref["coast.npz"]:
        raise ValueError("Unknown station panel")
    with np.load(bank / "coast.npz") as f:
        require_target(f)
        data = dict(f)
    jobs = scans(v2, recent, latest, data)
    values, now, times = [], [], []
    with ProcessPoolExecutor(
        workers, initializer=c.grid.live.cv2.setNumThreads, initargs=(1,)
    ) as pool:
        for i, (p, anchor, elapsed) in enumerate(pool.map(replay, jobs, chunksize=4)):
            values.append(p)
            now.append(anchor)
            times.append(elapsed)
            if i % 100 == 0:
                print(
                    "Completed", i + 1, "median seconds", np.median(times), flush=True
                )
    np.testing.assert_allclose(now, data["prob"][:, 0], atol=1e-7, rtol=0)
    with np.load(bank / "spatial.npz") as saved:
        _, rows, cols = np.intersect1d(
            data["issue"], saved["issue"], return_indices=True
        )
        delta = np.abs(np.array(values)[rows] - saved["spatial_flow"][cols])
        print("Shared issue count and max difference", len(rows), delta.max())
        np.testing.assert_allclose(delta, 0, atol=1e-6, rtol=0)
    np.savez(output, issue=data["issue"], motion=values, seconds=times)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bank", "v2", "recent", "latest", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--workers", type=int, default=4)
    run(**vars(parser.parse_args()))
