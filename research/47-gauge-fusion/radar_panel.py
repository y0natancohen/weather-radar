"""Summarize real IMS radar echoes at every station and offshore, preserving unavailable scans."""

import csv
import gzip
import os
import re
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
from PIL import Image, UnidentifiedImageError
from sources import CACHE, MONTHS, ROOT, SITES

sys.path.insert(0, str(ROOT))
from research.models import LEGEND, pixel

ZONE = ZoneInfo("Asia/Jerusalem")
# The two offshore rings sample approaching cells from three common bearings.
PATCHES = (
    (0, 0, 1),
    (0, 0, 4),
    (0, 0, 12),
    (-7, 0, 4),
    (-7, -6, 4),
    (-7, 6, 4),
    (-18, 0, 6),
    (-18, -12, 6),
    (-18, 12, 6),
    (7, 0, 4),
)
SAMPLE_POINTS = None


def station_coords():
    coords = dict(SITES)
    with gzip.open(ROOT / "research/47-gauge-fusion/municipal.csv.gz", "rt") as f:
        for r in csv.DictReader(f):
            if r["map_station_id"] not in ("82", "83"):
                coords[r["map_station_id"]] = (
                    float(r["latitude"]),
                    float(r["longitude"]),
                )
    coords.update(
        IGIVAT1=(32.080, 34.801), IHERZL11=(32.165, 34.840), ITELAV7=(32.105, 34.790)
    )
    return coords


def initialize(coords):
    global SAMPLE_POINTS
    xy = np.asarray([pixel(*point) for point in coords.values()])[:, None, :]
    radii = np.array(PATCHES)[:, 2]
    bounds = xy + np.array(PATCHES)[None, :, :2]
    lo = (bounds - radii[None, :, None]).min(axis=(0, 1))
    hi = (bounds + radii[None, :, None] + 1).max(axis=(0, 1))
    left, top = (bounds - lo - radii[None, :, None]).transpose(2, 0, 1)
    width = 2 * radii + 1
    SAMPLE_POINTS = ((*lo, *hi), left, top, width)


def extract(job):
    epoch, path = job
    box, left, top, width = SAMPLE_POINTS
    try:
        with Image.open(path) as im:
            if (im.size, im.mode, im.info.get("transparency")) != ((940, 940), "P", 0):
                return epoch, None
            raw = np.asarray(im.crop(box))
            palette = np.asarray(im.getpalette(), np.float32).reshape(-1, 3)
    except (UnidentifiedImageError, OSError) as exc:
        if isinstance(exc, UnidentifiedImageError) or "truncated" in str(exc).lower():
            return epoch, None
        raise
    if np.any(np.ptp(palette[np.unique(raw[raw != 0])], axis=1) == 0):
        return epoch, None
    rank = 1 + ((palette[:, None] - LEGEND[None]) ** 2).sum(2).argmin(1)
    rank[0] = 0
    stats = []
    for field in (raw != 0, rank[raw]):
        integral = np.pad(field.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        total = (
            integral[top + width, left + width]
            - integral[top, left + width]
            - integral[top + width, left]
            + integral[top, left]
        )
        stats.append(total / width**2)
    return epoch, np.concatenate(stats, axis=1).astype(np.float32)


def main(archive_root):
    copies = defaultdict(set)
    for base in (archive_root, CACHE / "scans"):
        for folder, dirs, files in os.walk(base):
            dirs[:] = [d for d in dirs if d not in (".git", ".venv", "__pycache__")]
            for name in files:
                if re.fullmatch(r"[0-9]{12}\.png", name):
                    path = Path(folder, name)
                    if path.is_file():
                        copies[path.stem].add(path.resolve())
    images = {}
    for stamp, paths in copies.items():
        first, *others = sorted(paths)
        if all(first.read_bytes() == other.read_bytes() for other in others):
            images[stamp] = first
    coords = station_coords()
    months = {f"{y:04d}{m:02d}" for y, m in MONTHS}
    work = []
    for stamp, path in sorted(images.items()):
        if stamp[:6] not in months:
            continue
        d = datetime.strptime(stamp, "%Y%m%d%H%M").replace(tzinfo=ZONE)
        if d.utcoffset() == d.replace(fold=1).utcoffset():
            work.append((int(d.timestamp()) // 60, path))
    clocks, values = [], []
    with ProcessPoolExecutor(6, initializer=initialize, initargs=(coords,)) as pool:
        for epoch, value in pool.map(extract, work, chunksize=64):
            if value is not None:
                clocks.append(epoch)
                values.append(value)
    np.savez_compressed(CACHE / "radar.npz", t=clocks, x=values, names=list(coords))
    print(len(clocks), "usable timestamps of", len(work), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
