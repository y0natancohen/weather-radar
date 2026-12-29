"""Replay matched forecasts through the grid, both predictors and the phone reader."""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

RESEARCH = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(RESEARCH / "72-five-minute"), str(RESEARCH / "77-radar-intensity"),
                str(RESEARCH / "76-station-calibration"), str(RESEARCH.parent / "serving")]
import coast72 as archive
import mobile
import predictor
from replay_station import FUTURE, PANEL_SHA256, release
from rps_score import LEADS
from score import Benchmark, checksum

MODEL = predictor.TAPERED_MODEL
CONFIG = dict(predictor.CONFIG, model=MODEL, predictor=predictor.TAPERED)
CANDIDATE = predictor.TaperedPredictor(CONFIG)
ANCHORS = [h // 5 for h in LEADS]


def jobs(v2, recent, latest, issues):
    motion = archive.read_values(release.study.MOTION / "predictions.csv.gz", "p_rain")
    frozen = [(int(datetime.fromisoformat(t).timestamp()), paths, [motion[t, h] for h in FUTURE])
              for t, paths in archive.jobs(Benchmark(v2))]
    np.testing.assert_array_equal([t for t, _, _ in frozen], issues[:561])
    early = archive.read_ledger(recent, archive.EARLY)
    late = archive.read_ledger(latest, release.read(release.HERE / "decision.json")["latest"]["source"])
    radar = {int(t): rows for t, rows in early["radar"].items()}
    for t, received, key in late["radar"]:
        if radar.setdefault(t, [[received, key]]) != [[received, key]]:
            raise ValueError("Conflicting radar receipts")
    images = early["images"] | late["images"]
    station = dict(release.study.load_archive(release.study.MOTION / "coast.json.gz")["issues"])
    station.update(late["coast"])
    yield from frozen
    for t in issues[561:]:
        yield t, archive.frames_as_of(t, radar, images), station[t]


def extract(job):
    t, paths, _ = job
    grid = archive.grid
    x, y = np.asarray(grid.live.pixel(*grid.live.COAST)) - grid.live.CENTER + 41
    projected = grid.regional.learned.features([archive.decode(p) for p in paths])
    return t, projected[:, y-12:y+13, x-12:x+13].copy()


def replay(job):
    t, paths, wet = job
    frames = [archive.decode(p) for p in paths]
    grid = archive.grid.build_grid(datetime.fromtimestamp(t, UTC), frames, config=CONFIG)
    # The matched archive supplies expert values, not publication latency.
    grid["published_at"] = t + 10
    model = CONFIG["coast"]
    coast = dict(station="coast", model=model, issue_time=t, published_at=t + 20,
                 leads=[dict(model=model, lead_minutes=h, wet_probability=p)
                        for h, p in zip(FUTURE, wet, strict=True)])
    bars = []
    decisions = []
    for predictor_impl in (predictor.CHAMPION, CANDIDATE):
        source = grid if predictor_impl is CANDIDATE else {k: v for k, v in grid.items() if k != "station_rate"}
        snapshot = predictor_impl.predict(source, coast, t + 30)
        phone = mobile.forecast(snapshot, archive.grid.live.COAST, "coast", t + 30, timeline=True)
        rows = sorted(phone["forecasts"] + phone["intermediate"], key=lambda row: row["lead_minutes"])
        if [row["lead_minutes"] for row in rows] != list(range(0, 61, 5)):
            raise ValueError("Incomplete reader timeline")
        bars.append([row["probabilities"] for row in rows])
        decisions.append([row["rain_signal"] for row in rows])
    if decisions[0] != decisions[1]:
        raise ValueError("Changed rain signal")
    return t, grid["station_rate"], bars


def reconstruct(panel, args):
    issues = panel["issue"].tolist()
    tasks = jobs(args.v2, args.recent, args.latest, issues)
    with ProcessPoolExecutor(6, initializer=archive.grid.live.cv2.setNumThreads, initargs=(1,)) as pool:
        if args.patches:
            times, patches = zip(*pool.map(extract, tasks, chunksize=8), strict=True)
            np.testing.assert_array_equal(times, issues)
            with args.output.open("xb") as f:
                np.savez_compressed(f, issue=times, patches=patches)
            return
        rows = []
        for i, row in enumerate(pool.map(replay, tasks, chunksize=4)):
            rows.append(row)
            if i % 100 == 0:
                print("Replayed", i + 1, flush=True)
    times, rates, predictions = map(np.asarray, zip(*rows, strict=True))
    np.testing.assert_array_equal(times, issues)
    with args.output.open("xb") as f:
        np.savez(f, rates=rates, v7=predictions[:, 0], candidate=predictions[:, 1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patches", action="store_true", help="Rebuild the evaluation patch archive")
    for name in ("panel", "v2", "recent", "latest", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    if checksum(args.panel) != PANEL_SHA256:
        raise ValueError("Unexpected Coast panel")
    with np.load(args.panel) as source:
        panel = dict(source)
    reconstruct(panel, args)


if __name__ == "__main__":
    main()
