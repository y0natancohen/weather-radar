"""Rebuild the timeline on untouched dates and the proposed extra cutoff rows."""

import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

import numpy as np
from candidate84 import MotionPredictor, predictor
from project import GRID, REGION, archive, frames, open_history
from replay82 import mobile
from score import checksum

WEEK = "1a46c15b63c3d5ffa090fa2173e59b9461a9c9dbd2dcf9f28a11c477b2da842a"
FUTURE = predictor.LEADS[1:]
ALL = tuple(range(5, 61, 5))


def records(path):
    if checksum(path) != WEEK:
        raise ValueError("Unknown December 28 archive")
    banks = {"served": {}, "coast": {}}
    with gzip.open(path) as stream:
        for line in stream:
            key, row = json.loads(line)
            if key in banks:
                t = row["issue_time"]
                if t % 300 or t in banks[key]:
                    raise ValueError("Invalid or duplicate issue")
                banks[key][t] = row
    return banks["served"], banks["coast"]


def schedule(data, served):
    times = data["issue"]
    last = times[data["matched_split"] > 0].max()
    # Keep the entire input and verification interval clear of the preceding fit.
    eligible = (times > last + 87 * 60) & (times <= max(served))
    eligible &= (data["timing"] == "on_time") & (data["ticks"] >= 0).all(1)
    return np.array([int(t) for t in times[eligible] if t in served and served[t]["coast_cell"] is not None])


def task(job):
    t, raw, station, published = job
    images = [archive.decode(p) for p in raw]
    REGION.motion.model()
    # Share the two flow fields and the regional projection across all twelve leads.
    with patch.object(REGION.motion, "LEADS", ALL):
        grid = GRID.build_grid(datetime.fromtimestamp(t, UTC), images)
    x, y = predictor.station_cell(grid["grid"])
    extra = [grid["motion"].pop(str(h))[y][x] for h in FUTURE]
    other = [grid["motion"][str(h)][y][x] for h in predictor.INTERMEDIATE]
    if station is None:
        return t, extra, other, None, None
    if not t <= station["published_at"] <= published < t + 300:
        raise ValueError("Station unavailable at publication")
    grid["published_at"] = published
    coast = dict(station, station="coast")
    base = predictor.CHAMPION.predict(grid, coast, published)
    candidate = MotionPredictor().predict(dict(grid, coast_motion=extra), coast, published)
    output = []
    for snap in (base, candidate):
        if snap["coast_cell"] != [x, y]:
            raise ValueError("Unmatched Coast replay")
        wet = {r["minutes"]: r["wet_probability"][y][x] for r in snap["leads"]}
        wet.update({int(h): v[y][x] for h, v in snap["intermediate"].items()})
        output.append([wet[h] for h in range(0, 61, 5)])
    shares = [mobile.intensity(row, x, y) for row in base["leads"]]
    return t, extra, other, output, shares


def rebuild(data, day, args):
    served, stations = records(args.week)
    extra = schedule(data, served)
    added = day["issue"][day["proposed_fit"]]
    times = np.r_[extra, added]
    if not np.all(np.diff(times) > 0):
        raise ValueError("Schedule overlap")
    jobs = (
        (t, raw, stations[t], served[t]["published_at"]) if t in served else (t, raw, None, None)
        for t, raw in zip(times.tolist(), frames(data, times), strict=True)
    )
    with ProcessPoolExecutor(6, initializer=GRID.live.cv2.setNumThreads, initargs=(1,)) as pool:
        rows = []
        for i, row in enumerate(pool.map(task, jobs, chunksize=4), 1):
            rows.append(row)
            if i % 100 == 0:
                print(i, "of", len(times), flush=True)
    stamps, motion, intermediate, wet, shares = zip(*rows, strict=True)
    np.testing.assert_array_equal(stamps, times)
    np.testing.assert_allclose(motion[len(extra) :], day["motion"][day["proposed_fit"]], rtol=0, atol=1e-12)
    with args.output.open("xb") as f:
        np.savez_compressed(
            f,
            issue=times,
            motion=motion,
            intermediate=intermediate,
            wet=wet[: len(extra)],
            shares=shares[: len(extra)],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("history", "week", "day", "output"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    with open_history(args.history) as data, np.load(args.day) as day:
        rebuild(data, day, args)
