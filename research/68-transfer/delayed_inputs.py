"""Post hoc transfer to the same delayed and on-time verification rows as Phase 67."""

import argparse
import base64
import gzip
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from station import station

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "67-latency"))
from latency import radar, split_labels


def calculate(job):
    raw, extra = job
    return station(
        radar.grid, [radar.decode(x) for x in raw], radar.grid.live.COAST, extra
    )


def replay(ledger, forecasts, output):
    data = json.loads(gzip.decompress(radar.verified(ledger, radar.LEDGER)))
    schedule = radar.schedule()
    selected = {}
    for t, _ in schedule["issues"]:
        item = radar.freshest(data["radar"], t)
        if item is not None:
            selected[t] = item
    stamps = np.array(list(selected))
    extra = np.array([v[0] for v in selected.values()])
    _, hold, y = split_labels(schedule, stamps)
    with np.load(forecasts) as ref:
        np.testing.assert_array_equal(stamps, ref["issue"])
        np.testing.assert_array_equal(extra, ref["extra"])
        adjusted = ref["adjusted"][hold]
    jobs = []
    for t in stamps[hold]:
        delay, images = selected[t]
        jobs.append(
            (
                [base64.b64decode(data["images"][h], validate=True) for h in images],
                delay,
            )
        )
    predictions = []
    with ProcessPoolExecutor(
        6, initializer=radar.grid.live.cv2.setNumThreads, initargs=(1,)
    ) as pool:
        for row in pool.map(calculate, jobs, chunksize=4):
            predictions.append(row)
            if len(predictions) % 100 == 0:
                print(len(predictions), flush=True)
    x, tracks, patch = map(np.stack, zip(*predictions, strict=True))
    np.savez(
        output,
        issue=stamps[hold] // 60,
        x=x,
        tracks=tracks,
        patch=patch,
        labels=y[hold],
        adjusted=adjusted,
        extra=extra[hold],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("ledger", "forecasts", "output"):
        parser.add_argument(key, type=Path)
    replay(**vars(parser.parse_args()))
