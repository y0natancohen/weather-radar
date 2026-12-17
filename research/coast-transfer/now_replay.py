"""Score the fixed sigma-one Now smoother on the complete Phase 59 test cohorts."""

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

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / s) for s in ("59-local", "coast-benchmark")]
sys.path.insert(0, str(HERE.parents[1] / "serving"))
from decisions import best_threshold, counts
from nowcast import predict
from run_output import run_output
from score import TARGET, checksum
from train import historical, recent, splits

MODEL = "regional_phase59_smooth"
ARCHIVE = "now_predictions.csv.gz"
REPORT = "now_replay.json"


def cohorts():
    issues, x, ranks, labels, weights = historical()
    test = splits(issues)[2]
    with gzip.open(HERE.parent / "59-local/recent.csv.gz") as f:
        stamps = np.loadtxt(f, delimiter=",", usecols=0)
    return [
        (issues[test], x[test], ranks[test], labels[test], weights[test]),
        (stamps, *recent()),
    ]


@lru_cache(maxsize=12)
def frame(path):
    from panel59 import live

    return live.image_fields(io.BytesIO(path) if isinstance(path, bytes) else path)


def project(paths):
    from panel59 import live, local_ranks

    live.cv2.setNumThreads(1)
    frames = [frame(path) for path in paths]
    local = local_ranks(frames).astype(float)
    projected = np.zeros((3, 25, 25))
    if any(mask.any() for mask, _ in frames[-2:]):
        col, row = live.pixel(*live.COAST)
        x = col - live.CENTER[0] + live.HALF_SCORE
        y = row - live.CENTER[1] + live.HALF_SCORE
        grids = live.features(frames, (2,))
        for i, key in enumerate(("combined", "rank", "persistence")):
            projected[i] = grids[key][0, y - 12 : y + 13, x - 12 : x + 13]
    wet, _ = predict(*projected, *local)
    axis = np.arange(-12, 13)
    weights = np.exp(-0.5 * (axis[:, None] ** 2 + axis[None, :] ** 2))
    return [
        *projected[:, 12, 12],
        *local[:, 12, 12],
        wet[12, 12],
        np.sum(wet * (weights / weights.sum())),
    ]


def paths_for_recent(data, minutes):
    from live59 import latest_sequence

    for minute in minutes:
        age, sequence = latest_sequence(data["radar"], int(minute) * 60)
        if age != 0:
            raise ValueError(f"Incomplete issue-time sequence at {minute}")
        images = []
        for digest in sequence:
            raw = base64.b64decode(data["images"][digest], validate=True)
            if hashlib.sha256(raw).hexdigest() != digest:
                raise ValueError("Invalid radar checksum")
            images.append(raw)
        yield images


def extract(manifest, ledger):
    from panel59 import live

    past, latest = cohorts()
    images = json.loads(manifest.read_bytes())
    jobs = [[images[live.scan_stamp(t - lag)] for lag in live.OFFSETS] for t in past[0]]
    with gzip.open(ledger) as f:
        jobs.extend(paths_for_recent(json.load(f), latest[0]))
    with ProcessPoolExecutor(max_workers=5) as pool:
        return np.asarray(list(pool.map(project, jobs, chunksize=16)))


def reference():
    past, latest = cohorts()
    issue, x, ranks, y, w = [
        np.concatenate(pair) for pair in zip(past, latest, strict=True)
    ]
    if (
        not (np.diff(issue) > 0).all()
        or not np.array_equal(w, w.astype(int))
        or (w <= 0).any()
    ):
        raise ValueError("Invalid Phase 59 issue order or sampling weights")
    fields = np.column_stack((x[:, 1] ** 2, x[:, 2:], ranks[:, [1, 3]]))
    center, _ = predict(*fields.T)
    return issue, np.column_stack((fields, center)), y > 0, w.astype(int), len(past[0])


def score_rows(rows, ref):
    issue, fields, truth, weights, split = ref
    if rows.shape != (len(issue), 2) or not np.array_equal(rows[:, 0], issue):
        raise ValueError("Now issue keys differ from the Phase 59 cohorts")
    smoothed = rows[:, 1]
    if not ((smoothed >= 0) & (smoothed <= 1)).all():
        raise ValueError("Invalid smoothed Now probability")
    center = fields[:, -1]
    if np.average((smoothed - truth) ** 2, weights=weights) >= np.average(
        (center - truth) ** 2, weights=weights
    ):
        raise ValueError("Smoothed Now did not improve the pooled Brier score")

    def sample(mask):
        def brier(p):
            return round(
                float(np.average((p[mask] - truth[mask]) ** 2, weights=weights[mask])),
                12,
            )

        return {
            "issues": len(issue[mask]),
            "wet": int(truth[mask].sum()),
            "weight": int(weights[mask].sum()),
            "phase59": brier(center),
            "smoothed": brier(smoothed),
        }

    pooled = sample(slice(None))
    decisions = list(
        zip(
            np.repeat(smoothed, weights).tolist(),
            np.repeat(truth, weights).tolist(),
            strict=True,
        )
    )
    threshold = best_threshold(decisions)
    return {
        "model": MODEL,
        "target_id": TARGET,
        "historical": sample(slice(split)),
        "recent": sample(slice(split, None)),
        "pooled": pooled,
        "release_threshold": threshold,
        "refit": counts(decisions, threshold),
    }


def report(path, ref):
    with gzip.open(path) as f:
        rows = np.loadtxt(f, delimiter=",")
    return dict(
        score_rows(rows, ref),
        archive_sha256=checksum(path),
        fit_sha256=checksum(HERE.parent / "59-local/model.json"),
    )


def check_decision(directory=HERE):
    expected = json.loads((directory / REPORT).read_bytes())
    if report(directory / ARCHIVE, reference()) != expected:
        raise ValueError("Now release report does not match the paired predictions")
    return expected


def publish(projected, destination):
    ref = reference()
    issue, fields = ref[:2]
    # The source projection CSV uses eight significant digits. Verify all five inputs
    # and the untouched center probability before accepting the neighborhood mean.
    np.testing.assert_allclose(projected[:, :6], fields, rtol=0, atol=5e-7)
    payload = "#issue_minute,p_rain\n"
    payload += "".join(
        f"{int(t)},{p!r}\n"
        for t, p in zip(issue, projected[:, 6].tolist(), strict=True)
    )
    with run_output(destination) as out:
        archive = out / ARCHIVE
        archive.write_bytes(gzip.compress(payload.encode(), mtime=0))
        (out / REPORT).write_text(
            json.dumps(report(archive, ref), indent=2, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "manifest",
        type=Path,
        help="Phase 32 radar.inventory()[0] serialized as JSON with default=str",
    )
    parser.add_argument(
        "ledger",
        type=Path,
        help="Private export with IMS receipts and images for the exact recent cohort",
    )
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    publish(extract(args.manifest, args.ledger), args.destination)
