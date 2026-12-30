"""Project the two registered tracks and the 23 Coast fields on exact quartets."""

import argparse
import base64
import gzip
import hashlib
import io
import json
import sqlite3
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

R = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R / "62-radar-tracking"), str(R)]
import transfer as t
import transport

from research.models import GRID, UnsupportedFrame, image_fields

AGES = (1500, 1200, 900, 600)
ZONE = ZoneInfo("Asia/Jerusalem")
START = int(datetime(2026, 11, 23, tzinfo=ZONE).timestamp())
INDEX = "9d0d081a5828ec816cc1cf13cfb6a9da617cd83b04aae232e3ff2f9977079f58"


def project(images):
    frames = [t.frame(image) for image in images]
    patch, velocity = t.coast_spatial.project_frames(frames)
    x, y = np.subtract(t.live.pixel(*t.live.COAST), t.live.CENTER) + t.live.HALF_SCORE
    row, col = GRID[[y, x]]
    # The original matched panel uses double precision here, unlike panel59's float32 blur.
    local = [
        rank[row - 1 : row + 2, col - 1 : col + 2].mean(dtype=float)
        for _, rank in frames[-1:-3:-1]
    ]
    kernel = t.coast_spatial.motion_kernel(velocity[None, 1:])[0]
    area = np.einsum("hyx,hfyx->hf", kernel, patch[1:])
    flows = transport.flows(frames, ("rank", "lk"))
    tracks = np.stack(
        [
            t.summaries(transport.forecast(frames, flows[name], (5, 8, 14), kind))
            for name, kind in (("rank", "pure"), ("lk", "combined"))
        ],
        axis=1,
    )
    x = np.sqrt(
        np.concatenate(
            [patch[:, :, 12, 12].ravel(), local, area.ravel(), tracks.ravel()]
        )
    )
    if x.shape != (47,) or not np.isfinite(x).all():
        raise ValueError("Invalid projected radar features")
    return x


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def seconds(key):
    dt = datetime.strptime(key, "%Y%m%d%H%M").replace(tzinfo=ZONE)
    if dt.utcoffset() != dt.replace(fold=1).utcoffset() or dt.minute % 5:
        raise ValueError("Ambiguous or off-grid radar time")
    return int(dt.timestamp())


def sources(root, archive, extra):
    index = (archive / "index.json").read_bytes()
    if digest(index) != INDEX:
        raise ValueError("Unexpected Phase 62 index")
    manifest = json.loads((archive / "manifest.json").read_bytes())
    radar = {}
    for k, row in json.loads(index).items():
        if "t" in row:
            ts = seconds(k)
            if ts != row["t"] * 60 or ts in radar:
                raise ValueError("Historical scan alignment")
            radar[ts] = (row["sha"], Path(manifest[k]), None, "phase62")
    with gzip.open(root / "ledger.gz") as stream:
        ledger = json.loads(next(stream))
        images = {}
        for line in stream:
            key, value = json.loads(line)
            if key == "complete":
                if value != len(images) or stream.read(1):
                    raise ValueError("Ledger trailer")
                break
            raw = base64.b64decode(value, validate=True)
            if digest(raw) != key or key in images:
                raise ValueError("Invalid tile")
            image_fields(io.BytesIO(raw))
            images[key] = raw
        else:
            raise ValueError("Incomplete ledger")
    for ts, received, key in ledger["radar"]:
        if ts % 300 or ts in radar or received < ts:
            raise ValueError("Conflicting scan or invalid receipt")
        radar[ts] = (key, images[key], received, "collector")
    for folder, name in [(extra, "phase47"), (root / "scans", "ims")]:
        for path in sorted(folder.glob("*.png")):
            ts = seconds(path.stem)
            raw = path.read_bytes()
            try:
                image_fields(io.BytesIO(raw))
            except UnsupportedFrame:
                if name != "phase47":
                    raise
                continue
            key = digest(raw)
            if ts in radar and radar[ts][0] != key:
                raise ValueError(f"Conflicting radar at {ts}")
            radar.setdefault(ts, (key, path, None, name))
    return radar, ledger


def quartets(radar):
    for last in sorted(radar):
        stamp = last + 600
        if all(stamp - h in radar for h in AGES):
            yield stamp, [radar[stamp - h] for h in AGES]


def compute(job):
    key, paths = job
    return key, project(paths).astype("<f8").tobytes()


def fingerprint(rows):
    return digest("".join(row[0] for row in rows).encode())


def extract(root, archive, extra):
    radar, _ = sources(root, archive, extra)
    db = sqlite3.connect(root / "features.db")
    db.execute(
        "CREATE TABLE IF NOT EXISTS features (key TEXT PRIMARY KEY, x BLOB NOT NULL)"
    )
    done = {k for (k,) in db.execute("SELECT key FROM features")}
    jobs = {}
    for stamp, rows in reversed(list(quartets(radar))):
        if stamp < START and not any(r[3] == "ims" for r in rows):
            continue
        key = fingerprint(rows)
        if key not in done:
            jobs[key] = [str(r[1]) if isinstance(r[1], Path) else r[1] for r in rows]
    print("Pending quartets", len(jobs), flush=True)
    with ProcessPoolExecutor(
        8, initializer=t.live.cv2.setNumThreads, initargs=(1,)
    ) as pool:
        for n, row in enumerate(pool.map(compute, jobs.items(), chunksize=24), 1):
            db.execute("INSERT INTO features VALUES (?,?)", row)
            if n % 500 == 0:
                print(n, flush=True)
                db.commit()
    db.commit()
    db.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "archive", "extra"):
        parser.add_argument(k, type=Path)
    extract(**vars(parser.parse_args()))
