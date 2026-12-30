"""Replay the production regional model and the experimental hour at the Coast pixel."""

import argparse
import csv
import gzip
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [
    str(ROOT),
    str(HERE.parent / "64-regional"),
    str(HERE.parent / "68-transfer"),
]
from benchmark_grid import LEADS, Scorer, checksum, grid
from station import station

from serving import transitions


def replay(job):
    t, paths = job
    frames = [grid.live.image_fields(path) for path in paths]
    fields = None
    if any(mask.any() for mask, _ in frames[-2:]):
        fields = grid.live.features(frames, (2, 5, 8, 14))
    candidate, current = grid.regional.predict_with_base(frames, fields)
    x, y = np.subtract(grid.live.pixel(*grid.live.COAST), grid.live.CENTER) + 31
    for h in LEADS:
        p, shares = candidate[h]
        if not np.all((p >= 0) & (p <= 1)) or not np.all((shares >= 0) & (shares <= 1)):
            raise ValueError("Invalid regional distribution")
        np.testing.assert_allclose(shares.sum(axis=2), 1, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(current[h][1], shares)
    np.testing.assert_array_equal(candidate[60][0], current[60][0])
    # The separate point replay computes the unused hour inputs without
    # putting additional flow computations on the regional serving path.
    point, tracks, _ = station(grid, frames, grid.live.COAST, 0)
    neural = transitions.neural(point[None], tracks[None])[0]
    np.testing.assert_allclose(
        transitions.blend15(current[15][0][y, x], neural[0]),
        candidate[15][0][y, x],
        atol=1e-8,
        rtol=0,
    )
    return (
        int(datetime.fromisoformat(t).timestamp()),
        [current[h][0][y, x] for h in LEADS],
        [candidate[h][0][y, x] for h in LEADS],
        neural[2],
        [current[h][1][y, x] for h in LEADS],
    )


def jobs(bench):
    snapshots = {}
    with gzip.open(bench.verified("eval.csv.gz"), "rt") as stream:
        for row in csv.DictReader(stream):
            issue = row["issue_utc"]
            if snapshots.setdefault(issue, row["snapshot"]) != row["snapshot"]:
                raise ValueError("Conflicting issue snapshot")
    for issue, path in sorted(snapshots.items()):
        with gzip.open(bench.verified(path)) as stream:
            packet = json.load(stream)
        if packet["issue_utc"] != issue or len(packet["radar"]) != 4:
            raise ValueError("Invalid radar snapshot")
        yield issue, [bench.verified(name) for name in packet["radar"]]


def run(directory, output):
    scorer = Scorer(directory)
    with ProcessPoolExecutor(
        4, initializer=grid.live.cv2.setNumThreads, initargs=(1,)
    ) as pool:
        rows = list(pool.map(replay, jobs(scorer.benchmark), chunksize=4))
    issue, current, candidate, neural60, shares = map(
        np.asarray, zip(*rows, strict=True)
    )
    if len(issue) != 561 or not np.all(np.diff(issue) > 0):
        raise ValueError("Expected 561 distinct increasing benchmark issues")
    np.savez_compressed(
        output,
        issue=issue,
        current=current,
        candidate=candidate,
        neural60=neural60,
        shares=shares,
        model=checksum(transitions.FIT_PATH),
        base=checksum(ROOT / "serving/regional.json"),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.directory, args.output)
