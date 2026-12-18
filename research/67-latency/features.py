"""Move the frozen regional projections forward by observed scan delay."""

import argparse
import base64
import gzip
import hashlib
import io
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.special import softmax

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "serving"), str(HERE.parent / "location")]
import grid
import regional
from replay_scans import COAST, quartet

from research.rain_target import require_target

LEADS = (15, 30, 60)
LEDGER = "e4ad684589e1e5c529bfad3fab305d5dc3a15926d2680e018d425dc6851d85e4"
SCANS = "dec4d7aaf323bff4e804cb283252fce06d9f10c35c5ecd5e6e2bc6adef390e59"
COAST_SHA = "133e2a301d0c8d7b2e12a2377b543cd1a27e9c8c341ded6c738686d4290d6824"


def verified(path, expected):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("Unexpected archive digest for " + path.name)
    return raw


def schedule():
    data = json.loads(gzip.decompress(verified(COAST, COAST_SHA)))
    require_target(data)
    return data


def freshest(radar, issue):
    for extra in range(4):
        chosen = quartet(radar, issue, extra)
        if chosen is not None:
            return extra, tuple(digest for _, digest in chosen)
    return None


def delayed_projections(frames, extra):
    learned = regional.learned
    tr = learned.tr
    steps = tuple(k + extra for k in (5, 8, 14))
    flow = tr.flows(frames, ["lk", "rank"])
    coverage, rank = tr.forecast(frames, flow["lk"], [steps[1]], "combined")
    combined = regional.tracker_features(coverage[0], rank[0], 30)
    _, rank = tr.forecast(frames, flow["rank"], [steps[2]])
    # Workers run in separate processes. Scope the lead shift to the feature
    # extractor so the trained network head stays tied to the requested lead.
    with patch.object(learned, "STEPS", steps):
        inputs = learned.features(frames)
    scores, _ = learned.infer(inputs, regional.model()["dual"])
    dual = regional.tracker_features(scores[2], rank[0], 60)
    return combined, dual


def predict(frames, extra):
    if extra not in range(4) or len(frames) != 4:
        raise ValueError("Expected a valid delayed quartet")
    steps = tuple(k + extra for k in (2, 5, 8, 14))
    fields = None
    if any(mask.any() for mask, _ in frames[-2:]):
        fields = grid.live.features(frames, steps)
    x, y = np.asarray(grid.live.pixel(*grid.live.COAST)) - grid.live.CENTER + 31
    if extra:
        with patch.object(
            regional, "projections", lambda f: delayed_projections(f, extra)
        ):
            rows = regional.design(frames, fields)
    else:
        rows = regional.design(frames, fields)
    beta = regional.model()["coefficients"]
    return [1 - softmax(rows[h][y, x] @ beta[str(h)])[0] for h in LEADS]


@lru_cache(maxsize=16)
def decode(raw):
    return grid.live.image_fields(io.BytesIO(raw))


def run(job):
    images, extra = job
    return predict([decode(raw) for raw in images], extra)


def extract(ledger, scans, out):
    data = json.loads(gzip.decompress(verified(ledger, LEDGER)))
    images = {
        key: base64.b64decode(value, validate=True)
        for key, value in data["images"].items()
    }
    if any(hashlib.sha256(body).hexdigest() != key for key, body in images.items()):
        raise ValueError("Corrupt radar image")
    selected = {}
    for t, _ in schedule()["issues"]:
        row = freshest(data["radar"], t)
        if row is not None:
            selected[t] = row
    with np.load(io.BytesIO(verified(scans, SCANS))) as panel:
        np.testing.assert_array_equal(list(selected), panel["issue"])
        np.testing.assert_array_equal([r[0] for r in selected.values()], panel["extra"])
        np.testing.assert_array_equal(
            [r[1] for r in selected.values()], panel["images"]
        )
    keys = list(
        dict.fromkeys((ds, k) for extra, ds in selected.values() for k in (0, extra))
    )
    jobs = [([images[h] for h in ds], k) for ds, k in keys]
    print("jobs", len(jobs), flush=True)
    scores = {}
    with ProcessPoolExecutor(
        max_workers=3, initializer=grid.live.cv2.setNumThreads, initargs=(1,)
    ) as pool:
        for i, (key, probs) in enumerate(
            zip(keys, pool.map(run, jobs, chunksize=8), strict=True)
        ):
            scores[key] = probs
            if i % 100 == 0:
                print(i, flush=True)
    np.savez_compressed(
        out,
        issue=list(selected),
        extra=[a for a, _ in selected.values()],
        adjusted=[scores[ds, k] for k, ds in selected.values()],
        nominal=[scores[ds, 0] for _, ds in selected.values()],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ledger", type=Path)
    parser.add_argument("scans", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    extract(args.ledger, args.scans, args.out)
