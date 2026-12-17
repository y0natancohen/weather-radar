"""Reproduce the phase 44 radar-only lattice for its original quarter-hour clock."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import transport
from fields import LATTICE, POINTS
from inventory import OUT, ROOT, minute
from replay import index, quartet, read

sys.path.insert(0, str(ROOT / "research/05-sequence"))
from features import features

HERE = Path(__file__).resolve().parent
DATES = {
    "selection": ("20260201", "20260301"),
    "confirmation": ("20261123", "20261207"),
}
LEADS = (15, 30, 60)
STEPS = (5, 8, 14)
PIXELS = tuple(a + 8 for a in LATTICE)
METHODS = ("repeat", "advect", "lk", "lk_sigma2")


def predict(frames):
    old = features(frames, STEPS)["live"][:, *LATTICE]
    flow = transport.flows(frames, ("lk",))["lk"]
    new, _ = transport.forecast(frames, flow, STEPS)
    sigma2 = np.stack([cv2.GaussianBlur(p, (0, 0), 2)[PIXELS] for p in new])
    still = frames[-1][0][123:205, 123:205][PIXELS]
    return (
        np.stack((np.broadcast_to(still, old.shape), old, new[:, *PIXELS], sigma2))
        >= 0.5
    )


def summarize(counts, n, historical):
    out = {}
    for i, method in enumerate(METHODS):
        hit, fp, fn = map(int, counts[i].sum(axis=0))
        total = hit + fp + fn
        result = {
            "n": n * len(POINTS),
            "hit": hit,
            "fp": fp,
            "fn": fn,
            "csi": hit / total if total else None,
        }
        if method in ("repeat", "advect"):
            different = []
            for j, (x, y) in enumerate(POINTS):
                name = f"grid_{x}_{y}"
                reference = historical[name][method]
                actual = [n, *counts[i, j]]
                if actual != [reference[k] for k in ("n", "hit", "fp", "fn")]:
                    different.append(name)
            result["different_points"] = different
        out[method] = result
    return out


def run(block):
    if block == "confirmation" and not (HERE / "freeze.json").is_file():
        raise ValueError("overlapping confirmation requires a frozen radar comparison")
    cv2.setNumThreads(1)
    lo, hi = [minute(date + "0000") for date in DATES[block]]
    frames = index()
    origins = [
        s
        for s in range(lo - 70, hi - 10, 15)
        if all(s - lag in frames for lag in (0, 5, 10, 15))
    ]
    counts = np.zeros((3, len(METHODS), 9, 3), np.int64)
    keys = [[], [], []]
    diff = np.zeros((3, 2), np.int64)
    for s in origins:
        predicted = predict(quartet(s))
        for i, h in enumerate(LEADS):
            target = s + 10 + h
            if not lo <= target < hi or target not in frames:
                continue
            keys[i].append(s)
            y = read(target)[0][123:205, 123:205][PIXELS].astype(bool)
            p = predicted[:, i]
            counts[i] += np.stack([p & y, p & ~y, ~p & y], axis=-1)
            diff[i] += (p[2:] != p[1]).sum(axis=1)
    saved = json.loads((HERE.parent / "44-spatial/scores.json").read_text())[block][
        "grid"
    ]
    result = {}
    for i, h in enumerate(LEADS):
        reference = {name: rows[str(h)] for name, rows in saved.items()}
        summary = summarize(counts[i], len(keys[i]), reference)
        summary["lk_disagreements"], summary["lk_sigma2_disagreements"] = map(
            int, diff[i]
        )
        summary["epoch_minute_digest"] = hashlib.sha256(
            json.dumps(keys[i]).encode()
        ).hexdigest()
        result[str(h)] = summary
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("block", choices=DATES)
    args = parser.parse_args()
    output = OUT / "lattice"
    output.mkdir(exist_ok=True)
    report = json.dumps(run(args.block), indent=2, allow_nan=False) + "\n"
    (output / f"{args.block}.json").write_text(report)
    print(report)
