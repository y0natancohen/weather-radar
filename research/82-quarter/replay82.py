"""Replay matched forecasts through the grid, both predictors and the phone reader."""

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

RESEARCH = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(RESEARCH / "72-five-minute"),
    str(RESEARCH / "77-radar-intensity"),
    str(RESEARCH / "76-station-calibration"),
    str(RESEARCH.parent / "serving"),
]
import coast72 as archive
import mobile
import predictor
from replay_station import FUTURE, station_inputs
from coast_data import open_history

V7 = predictor.StationGridPredictor(json.loads((RESEARCH / "unified/champion-v7.json").read_bytes()))
MODEL = predictor.QUARTER_MODEL
CONFIG = dict(predictor.CONFIG, model=MODEL, predictor=predictor.QUARTER)
CANDIDATE = predictor.QuarterPredictor(CONFIG)


def jobs(history, issues):
    scans = history["scan_time"]
    expected = issues[:, None] - history["ages_seconds"]
    indices = np.searchsorted(scans, expected)
    np.testing.assert_array_equal(scans[indices], expected)
    offsets = history["scan_start"]
    images = history["scan_png"]
    wet, _, _, _ = station_inputs(issues)
    for t, row, probabilities in zip(issues.tolist(), indices, wet.tolist(), strict=True):
        frames = [images[offsets[i]:offsets[i + 1]].tobytes() for i in row]
        yield t, frames, probabilities


def replay(job):
    t, paths, wet = job
    frames = [archive.decode(p) for p in paths]
    grid = archive.grid.build_grid(datetime.fromtimestamp(t, UTC), frames, config=CONFIG)
    # The matched archive supplies expert values, not publication latency.
    grid["published_at"] = t + 10
    model = CONFIG["coast"]
    coast = dict(
        station="coast",
        model=model,
        issue_time=t,
        published_at=t + 20,
        leads=[
            dict(model=model, lead_minutes=h, wet_probability=p) for h, p in zip(FUTURE, wet, strict=True)
        ],
    )
    bars = []
    decisions = []
    for predictor_impl in (V7, CANDIDATE):
        source = (
            grid if predictor_impl is CANDIDATE else {k: v for k, v in grid.items() if k != "station_rate"}
        )
        snapshot = predictor_impl.predict(source, coast, t + 30)
        phone = mobile.forecast(snapshot, archive.grid.live.COAST, "coast", t + 30, timeline=True)
        rows = sorted(phone["forecasts"] + phone["intermediate"], key=lambda row: row["lead_minutes"])
        if [row["lead_minutes"] for row in rows] != list(range(0, 61, 5)):
            raise ValueError("Incomplete reader timeline")
        bars.append([row["probabilities"] for row in rows])
        decisions.append([row["rain_signal"] for row in rows])
    if decisions[0] != decisions[1]:
        raise ValueError("Changed rain signal")
    # Reconstructing wet from 1 - P(dry) can move an inclusive decision by one float.
    x, y = snapshot["coast_cell"]
    direct = {row["minutes"]: row["wet_probability"][y][x] for row in snapshot["leads"]}
    direct.update({int(h): v[y][x] for h, v in snapshot["intermediate"].items()})
    return t, grid["station_rate"], bars, [direct[h] for h in sorted(direct)]


def reconstruct(history, args):
    issues = history["issue"][history["matched_split"] > 0]
    tasks = jobs(history, issues)
    with ProcessPoolExecutor(6, initializer=archive.grid.live.cv2.setNumThreads, initargs=(1,)) as pool:
        rows = []
        for i, row in enumerate(pool.map(replay, tasks, chunksize=4)):
            rows.append(row)
            if i % 100 == 0:
                print("Replayed", i + 1, flush=True)
    times, rates, predictions, direct = map(np.asarray, zip(*rows, strict=True))
    np.testing.assert_array_equal(times, issues)
    with args.output.open("xb") as f:
        np.savez(f, issues=times, direct=direct, rates=rates, v7=predictions[:, 0], candidate=predictions[:, 1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("history", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with open_history(args.history) as history:
        reconstruct(history, args)


if __name__ == "__main__":
    main()
