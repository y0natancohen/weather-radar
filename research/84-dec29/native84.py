"""Rebuild all original paired issues through the release grid, predictor and phone reader."""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "82-quarter"))
from replay82 import archive, jobs, mobile, open_history, predictor


def replay(job):
    t, paths, wet = job
    inputs = archive.grid.build_grid(
        datetime.fromtimestamp(t, UTC), [archive.decode(p) for p in paths]
    )
    inputs["published_at"] = t + 10
    expert = predictor.CONFIG["coast"]
    coast = {
        "station": "coast",
        "model": expert,
        "issue_time": t,
        "published_at": t + 20,
        "leads": [
            {"model": expert, "lead_minutes": h, "wet_probability": p}
            for h, p in zip(predictor.LEADS[1:], wet, strict=True)
        ],
    }
    snapshot = predictor.CHAMPION.predict(inputs, coast, t + 30)
    phone = mobile.forecast(
        snapshot, archive.grid.live.COAST, "coast", t + 30, timeline=True
    )
    rows = sorted(
        phone["forecasts"] + phone["intermediate"], key=lambda r: r["lead_minutes"]
    )
    if [row["lead_minutes"] for row in rows] != list(range(0, 61, 5)):
        raise ValueError("Incomplete native timeline")
    x, y = snapshot["coast_cell"]
    direct = {row["minutes"]: row["wet_probability"][y][x] for row in snapshot["leads"]}
    direct.update({int(h): v[y][x] for h, v in snapshot["intermediate"].items()})
    return (
        t,
        [direct[h] for h in sorted(direct)],
        [r["probabilities"] for r in rows],
        [r["rain_signal"] for r in rows],
        [mobile.intensity(r, x, y) for r in snapshot["leads"]],
    )


def run(history, output):
    issues = history["issue"][history["matched_split"] > 0]
    with ProcessPoolExecutor(6) as pool:
        rows = []
        for i, row in enumerate(
            pool.map(replay, jobs(history, issues), chunksize=4), 1
        ):
            rows.append(row)
            if i % 100 == 0:
                print("Replayed", i, flush=True)
    times, wet, bars, signals, shares = map(np.asarray, zip(*rows, strict=True))
    np.testing.assert_array_equal(times, issues)
    with output.open("xb") as stream:
        np.savez_compressed(
            stream, issue=times, wet=wet, bars=bars, signals=signals, shares=shares
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("history", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with open_history(args.history) as data:
        run(data, args.output)
