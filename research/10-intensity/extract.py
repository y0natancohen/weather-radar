"""Extract causal IMS echo rank at Tel Aviv Coast at scan time and advected 25 minutes."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import lru_cache
import gzip
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
POINT = HERE.parent / "07-point"
sys.path[:0] = [str(POINT), str(HERE.parent.parent)]
from predictors import ENRICHED, RADAR_FOLDERS, X, Y, index_images, input_stamps
from models import GRID, image_fields
from round2_variants import _flow, _sample

COLUMNS = ("split", "scan", "scan_lead", "live", "rank", "local_rank")
DEFAULT = ("train_old", "train", "selection")


@lru_cache(maxsize=12)
def read(path):
    return image_fields(path)


def one(job):
    split, scan, paths = job
    cv2.setNumThreads(1)
    latest, rank = read(paths[-1])
    if not latest.any():
        return split, scan, 25, 0., 0., 0.
    masks = [read(path)[0] for path in paths[:-1]] + [latest]
    flow = _flow(masks)
    # A radius of eight pixels covers OpenCV's complete sigma-two Gaussian kernel.
    offsets = np.arange(-8, 9, dtype=np.float32)
    x, y = np.meshgrid(float(GRID[X]) + offsets, float(GRID[Y]) + offsets)
    local = cv2.GaussianBlur(rank, (0, 0), 2)[GRID[Y], GRID[X]]
    for _ in range(5):
        dx, dy = [_sample(v, x, y) for v in flow]
        x -= dx
        y -= dy
    def advected(field):
        projected = _sample(field, x, y)
        return cv2.GaussianBlur(projected, (0, 0), 2)[8, 8]
    return split, scan, 25, advected(latest.astype(np.float32)), advected(rank), local


def extract(splits, output, workers):
    files = index_images((*RADAR_FOLDERS, *ENRICHED, POINT / "cache/radar"))
    jobs = []
    for split in splits:
        for scan in json.loads((POINT / f"{split}-supported.json").read_text()):
            times = input_stamps(scan)
            if len(times) != 4:
                raise ValueError(f"Ambiguous radar timestamp {scan}")
            jobs.append((split, scan, [files[t] for t in times[-3:]]))
    with NamedTemporaryFile(dir=output.parent, delete=False) as temp:
        path = Path(temp.name)
    try:
        with gzip.open(path, "wt", newline="") as stream, ProcessPoolExecutor(workers) as pool:
            writer = csv.writer(stream)
            writer.writerow(COLUMNS)
            writer.writerows(pool.map(one, jobs, chunksize=12))
        os.replace(path, output)
    finally:
        path.unlink(missing_ok=True)
    print(f"Wrote {len(jobs)} scans to {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", nargs="+", default=DEFAULT,
                        choices=(*DEFAULT, "february", "november"))
    parser.add_argument("--output", type=Path, default=HERE / "features.csv.gz")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    extract(args.splits, args.output, args.workers)
