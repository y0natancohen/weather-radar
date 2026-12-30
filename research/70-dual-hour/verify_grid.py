"""Check the shipping hour against the independent point replay at every benchmark issue."""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "69-regional-release"))
from benchmark69 import LEADS, Scorer, grid, jobs


def project(job):
    stamp, paths = job
    frames = [grid.live.image_fields(path) for path in paths]
    snapshot = grid.build_grid(datetime.fromisoformat(stamp), frames)
    x, y = np.subtract(grid.live.pixel(*grid.live.COAST), grid.live.CENTER) + 31
    p = []
    shares = []
    for lead, row in zip(LEADS, snapshot["leads"][1:], strict=True):
        wet = np.array(row["wet_probability"])
        mix = np.array(row["wet_shares"])
        if (
            row["minutes"] != lead
            or not np.all((wet >= 0) & (wet <= 1))
            or not np.all(mix >= 0)
        ):
            raise ValueError("Invalid grid distribution")
        np.testing.assert_allclose(mix.sum(axis=2), 1, rtol=0, atol=1e-12)
        p.append(wet[y, x])
        shares.append(mix[y, x])
    return snapshot["issue_time"], p, shares, snapshot["station_radar_30"]


def verify(data, benchmark):
    with ProcessPoolExecutor(
        4, initializer=grid.live.cv2.setNumThreads, initargs=(1,)
    ) as pool:
        rows = list(pool.map(project, jobs(Scorer(data).benchmark), chunksize=4))
    issue, p, shares, original30 = map(np.asarray, zip(*rows, strict=True))
    with np.load(benchmark) as old:
        np.testing.assert_array_equal(issue, old["issue"])
        np.testing.assert_array_equal(original30, old["current"][:, 1])
        np.testing.assert_array_equal(shares, old["shares"])
        np.testing.assert_array_equal(p[:, :2], old["candidate"][:, :2])
        expected = old["neural60"]
        np.testing.assert_allclose(p[:, 2], expected, rtol=0, atol=1e-8)
        cutoff = 0.16328606096086296
        np.testing.assert_array_equal(p[:, 2] >= cutoff, expected >= cutoff)
        print(len(rows), "maximum hour error", np.max(abs(expected - p[:, 2])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("benchmark", type=Path)
    args = parser.parse_args()
    verify(args.data, args.benchmark)
