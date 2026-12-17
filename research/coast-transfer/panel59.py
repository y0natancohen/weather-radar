"""Reproduce both serving paths from the verified v2-centered input snapshots."""

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.special import softmax

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [
    str(ROOT / "research/coast-benchmark"),
    str(ROOT / "serving"),
    str(ROOT / "research/38-forward"),
    str(ROOT / "research"),
]
import nowcast
import previous_experiments as frozen
from calibration import horizon_models
from models import GRID
from rain_target import require_target
from score import LEADS, Benchmark, read_values
from sensor_archive import csv_rows, json_rows, minute

# The archived reference prepends a different score.py to the search path.
# isort: split
import extra_reference as live


def setup(directory):
    global bench, radar, models
    live.cv2.setNumThreads(1)
    bench = Benchmark(directory)
    radar = frozen.radar_images(bench, {"coast": frozen.lc.SITES["coast"]})
    models = (
        frozen.replay.coast_binary.load_model(),
        frozen.replay.coast_blend.load_model(),
        frozen.challenger.load_fit(),
    )


@lru_cache(maxsize=8)
def frame(name):
    return live.image_fields(bench.verified(name))


def project(job):
    stamp, name = job
    s = json_rows(bench.verified(name))
    if stamp != s["issue_utc"]:
        raise ValueError("Issue does not match snapshot")
    frames = [frame(n) for n in s["radar"]]
    patches, velocity = project_frames(frames)
    np.testing.assert_allclose(
        patches[1:, 0, 12, 12], np.array(s["radar_projection"])[:, 0], rtol=0, atol=1e-6
    )
    arms = frozen.forecast(s, radar, models)
    forecasts = [
        [arms[str(h)][k] for h in LEADS]
        for k in ("phase43", "phase47", "phase49_learned", "champion")
    ]
    return patches, velocity, forecasts, local_ranks(frames)


def local_ranks(frames):
    col, row = live.pixel(*live.COAST)
    x = col - live.CENTER[0] + live.HALF_SCORE
    y = row - live.CENTER[1] + live.HALF_SCORE
    cells = np.ix_(GRID[y - 12 : y + 13], GRID[x - 12 : x + 13])
    return np.stack(
        [live.cv2.blur(rank, (3, 3))[cells] for _, rank in frames[-1:-3:-1]]
    )


def project_frames(frames, extra_steps=0):
    patches = np.zeros((4, 3, 25, 25), dtype=np.float32)
    velocity = np.zeros((4, 2), dtype=np.float32)
    if any(mask.any() for mask, _ in frames[-2:]):
        col, row = live.pixel(*live.COAST)
        x = col - live.CENTER[0] + live.HALF_SCORE
        y = row - live.CENTER[1] + live.HALF_SCORE
        f = live.features(frames, tuple(k + extra_steps for k in (2, 5, 8, 14)))
        for j, k in enumerate(("combined", "rank", "persistence")):
            patches[:, j] = f[k][:, y - 12 : y + 13, x - 12 : x + 13]
        velocity[:] = np.column_stack([f[k][:, y, x] for k in ("vx", "vy")])
    return patches, velocity


@lru_cache(maxsize=1)
def phase57_coefficients():
    path = ROOT / "research/57-now/model.json"
    return np.asarray(json.loads(path.read_bytes()), dtype=float)


def phase57(growth, rank, persistence):
    # The frozen spatial correction uses the projection-only fit at every lead.
    logits = nowcast.features(growth, rank, persistence) @ phase57_coefficients()
    if not np.isfinite(logits).all():
        raise ValueError("Invalid Phase 57 features")
    return 1 - softmax(logits, axis=-1)[..., 0]


def probabilities(fields):
    local = nowcast.features(*fields[:, 0].T)
    results = json.loads((ROOT / "research/58-future/results.json").read_text())
    require_target(results)
    grid = horizon_models()
    old = json.loads((ROOT / "research/07-point/lock.json").read_text())["finalist"][
        "maps"
    ]["5/5"]

    def growth(raw, coeff):
        z = np.clip((raw - coeff["mean"][0]) / coeff["scale"][0], -10, 10)
        return 1 / (1 + np.exp(-(coeff["beta"][0] + coeff["beta"][1] * z)))

    out = {
        "p57": phase57(*fields[:, 0].T),
        "old_now": growth(fields[:, 0, 0], old),
    }
    out["grid"] = np.column_stack(
        [growth(fields[:, j, 0], grid[h][0]) for j, h in enumerate(LEADS, 1)]
    )
    for name in ("echo_local", "echo", "coverage", "selected"):
        probs = []
        for j, h in enumerate(LEADS, 1):
            fit = results["leads"][str(h)]
            design = nowcast.features(*fields[:, j].T)
            key = fit["choice"] if name == "selected" else name
            values = {
                "coverage": design[:, :2],
                "echo": design,
                "echo_local": np.column_stack([design, local[:, 1:]]),
            }
            probs.append(
                1
                - softmax(values[key] @ np.asarray(fit["coefficients"][key]), axis=1)[
                    :, 0
                ]
            )
        out["p58" if name == "selected" else name] = np.column_stack(probs)
    return out


def build(directory, output, workers):
    dataset = Benchmark(directory)
    jobs = []
    labels = []
    split = []
    for group in ("train", "eval"):
        path = dataset.verified(group + ".csv.gz")
        truth = read_values(path, "rain")
        for stamp, name in sorted(
            {(r["issue_utc"], r["snapshot"]) for r in csv_rows(path)}
        ):
            jobs.append((stamp, name))
            labels.append([truth[stamp, h] for h in LEADS])
            split.append(group)
    with ProcessPoolExecutor(workers, initializer=setup, initargs=(directory,)) as pool:
        rows = []
        for i, row in enumerate(pool.map(project, jobs, chunksize=32)):
            rows.append(row)
            if i % 256 == 0:
                print(i, len(jobs), flush=True)
    patches, velocity, values, local = map(np.asarray, zip(*rows, strict=True))
    fields = patches[:, :, :, 12, 12].astype(float)
    arms = dict(
        zip(("p43", "p47", "p49", "p51"), values.transpose(1, 0, 2), strict=True)
    )
    locked = read_values(dataset.verified("incumbent.csv.gz"), "p_rain")
    stamps = [s for (s, _), g in zip(jobs, split, strict=True) if g == "eval"]
    np.testing.assert_allclose(
        arms["p51"][np.array(split) == "eval"],
        [[locked[s, h] for h in LEADS] for s in stamps],
        rtol=0,
        atol=1e-12,
    )
    np.savez_compressed(
        output,
        issue=[minute(t) for t, _ in jobs],
        split=split,
        truth=labels,
        fields=fields,
        patches=patches,
        velocity=velocity,
        local=local,
        p59=nowcast.predict(*fields[:, 0].T, *local[:, :, 12, 12].astype(float).T)[0],
        **arms,
        **probabilities(fields),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    build(args.dataset, args.output, args.workers)
