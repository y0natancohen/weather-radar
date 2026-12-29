"""Replay matched forecasts through the grid, both predictors and the phone reader."""
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

RESEARCH = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(RESEARCH / "72-five-minute"), str(RESEARCH / "77-radar-intensity"),
                str(RESEARCH.parent / "serving")]
import coast72 as archive
import mobile
import predictor
import replay_radar as study
from replay_station import BENCH, FUTURE, PANEL_SHA256, analyze, release, review, save
from rps_score import LEADS, VERSION, benchmark_parser, read_json
from run_output import run_output
from score import Benchmark, checksum

MODEL = "near78_half_near"
CONFIG = dict(predictor.CONFIG, model=MODEL, predictor="station_grid_near")
CANDIDATE = predictor.NearRadarPredictor(CONFIG)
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


def replay(job):
    t, paths, wet = job
    frames = [archive.decode(p) for p in paths]
    grid = archive.grid.build_grid(datetime.fromtimestamp(t, UTC), frames)
    # The matched archive supplies expert values, not publication latency.
    grid["published_at"] = t + 10
    model = CONFIG["coast"]
    coast = dict(station="coast", model=model, issue_time=t, published_at=t + 20,
                 leads=[dict(model=model, lead_minutes=h, wet_probability=p)
                        for h, p in zip(FUTURE, wet, strict=True)])
    bars = []
    decisions = []
    for predictor_impl in (predictor.CHAMPION, CANDIDATE):
        snapshot = predictor_impl.predict(grid, coast, t + 30)
        phone = mobile.forecast(snapshot, archive.grid.live.COAST, "coast", t + 30, timeline=True)
        rows = sorted(phone["forecasts"] + phone["intermediate"], key=lambda row: row["lead_minutes"])
        if [row["lead_minutes"] for row in rows] != list(range(0, 61, 5)):
            raise ValueError("Incomplete reader timeline")
        bars.append([row["probabilities"] for row in rows])
        decisions.append([row["rain_signal"] for row in rows])
    if decisions[0] != decisions[1]:
        raise ValueError("Changed rain signal")
    return t, grid["station_rank_15"], bars


def reconstruct(panel, args):
    issues = panel["issue"].tolist()
    tasks = jobs(args.v2, args.recent, args.latest, issues)
    with ProcessPoolExecutor(6, initializer=archive.grid.live.cv2.setNumThreads, initargs=(1,)) as pool:
        rows = []
        for i, row in enumerate(pool.map(replay, tasks, chunksize=4)):
            rows.append(row)
            if i % 100 == 0:
                print("Replayed", i + 1, flush=True)
    times, ranks, predictions = map(np.asarray, zip(*rows, strict=True))
    np.testing.assert_array_equal(times, issues)
    return ranks, predictions[:, 0], predictions[:, 1]


def parity(panel, ranks, v7, candidate):
    np.testing.assert_array_equal(np.sqrt(ranks), panel["x"][:, 4])
    np.testing.assert_array_equal(candidate[:, 0], v7[:, 0])
    np.testing.assert_array_equal(candidate[:, :, 0], v7[:, :, 0])
    _, native, _ = study.forecasts(panel)
    expected = panel["mass"].copy()
    expected[:, ANCHORS] = native["half_near"]
    # Recover the intermediate wet shares independently from the research anchors.
    for left, right in zip(ANCHORS, ANCHORS[1:]):
        for k in range(left + 1, right):
            mix = (right - k) * expected[:, left, 1:] + (k - left) * expected[:, right, 1:]
            wet = 1 - expected[:, k, :1]
            expected[:, k, 1:] = wet * mix / mix.sum(axis=1, keepdims=True)
    errors = {}
    for key, actual, reference in (("v7", v7, panel["mass"]), ("near", candidate, expected)):
        np.testing.assert_allclose(actual, reference, atol=1e-7, rtol=0)
        errors[key] = np.abs(actual - reference).max(axis=(0, 2)).tolist()
    return errors


def score(panel, ranks, v7, candidate, bench, output):
    errors = parity(panel, ranks, v7, candidate)
    frozen, later = panel["split"] == 1, panel["split"] == 2
    bridge = read_json(BENCH / "v7-rate-map.json")[0]
    matrix = np.asarray([bridge[str(h)] for h in LEADS])
    native = {"total_center": v7[:, ANCHORS], "half_near": candidate[:, ANCHORS]}
    bars = {key: np.einsum("nhi,hij->nhj", mass, matrix) for key, mass in native.items()}
    with run_output(output) as out:
        result = dict(model=MODEL, max_absolute_error=errors)
        for split, use in (("frozen", frozen), ("later", later)):
            result[split] = analyze(panel, bars, native, use, out if split == "frozen" else None,
                                    prefix="near78_", pairs=[])
            result[split]["bursts"] = study.burst_report(panel, use, bars)
        decision = review(bench, out / "half_near", panel, later, bars["half_near"])
        if decision["candidate"]["model"] != MODEL:
            raise ValueError("Candidate identity mismatch")
        for name in ("status", "delta_rps", "benchmark_sha256", "metric_id", "target_id"):
            result[name] = decision[name]
        result["official_v7"] = decision["incumbent"]["rps"]
        result["refit"] = decision["decisions"]["leads"]
        save(out / "results.json", result)


def main():
    parser = benchmark_parser(__doc__)
    for name in ("panel", "v2", "recent", "latest", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    if checksum(args.panel) != PANEL_SHA256:
        raise ValueError("Unexpected Coast panel")
    with np.load(args.panel) as source:
        panel = dict(source)
    ranks, v7, candidate = reconstruct(panel, args)
    score(panel, ranks, v7, candidate, args.data / VERSION, args.output)


if __name__ == "__main__":
    main()
