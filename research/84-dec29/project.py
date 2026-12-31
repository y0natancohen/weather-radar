"""Evaluate the existing motion network at Coast on the future anchors and a +55 control."""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from capture import START, STOP

R = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R / name) for name in ("82-quarter", "coast-benchmark")]
from replay82 import archive, open_history

GRID = archive.grid
REGION = GRID.regional
LEADS = (15, 30, 55, 60)


def project(raw):
    frames = [archive.decode(p) for p in raw]
    fields = None
    if any(mask.any() for mask, _ in frames[-2:]):
        fields = GRID.live.features(frames, (2, 5, 8, 14))
    _, context, flow = REGION._design(frames, fields)
    steps = [(h + 10) // 5 for h in LEADS]
    trajectories = [REGION.learned.tr.forecast(frames, flow[k], steps) for k in ("rank", "lk")]
    wet = REGION.motion.predict(*context, trajectories, leads=LEADS)
    x, y = np.subtract(GRID.live.pixel(*GRID.live.COAST), GRID.live.CENTER) + 31
    return [wet[str(h)][y][x] for h in LEADS]


def frames(data, times):
    scans = data["scan_time"]
    wanted = times[:, None] - data["ages_seconds"]
    indices = np.searchsorted(scans, wanted)
    np.testing.assert_array_equal(scans[indices], wanted)
    offset, raw = data["scan_start"], data["scan_png"]
    for row in indices:
        yield [raw[offset[i] : offset[i + 1]].tobytes() for i in row]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("history", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with open_history(args.history) as data:
        issue = data["issue"]
        day = (issue >= START - 3600) & (issue < STOP)
        times = np.r_[issue[day], issue[data["matched_split"] > 0]]
        with ProcessPoolExecutor(5, initializer=GRID.live.cv2.setNumThreads, initargs=(1,)) as pool:
            rows = []
            for i, row in enumerate(pool.map(project, frames(data, times), chunksize=5), 1):
                rows.append(row)
                if i % 100 == 0:
                    print(i, flush=True)
        with args.output.open("xb") as f:
            np.savez(f, issue=times, wet=np.array(rows))
