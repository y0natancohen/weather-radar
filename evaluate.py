# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy>=1.26,<3", "pillow>=10,<13", "opencv-python-headless>=4.9,<5", "pysteps==1.19.0"]
# ///
"""Replay timestamp-named IMS PNGs. Times are local scan times."""

import argparse
import json
import sys
from collections import Counter
from contextlib import redirect_stdout
from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

# pySTEPS announces its settings on import; stdout is the machine-readable report.
with redirect_stdout(sys.stderr):
    from pysteps.motion.lucaskanade import dense_lucaskanade

from rain import EAST, NORTH, SOUTH, WEST, mercator

LEADS = (1, 2, 3, 6, 12)
METHODS = ("stationary", "translation", "local_flow", "lucas_kanade")
HALF_INPUT = 164
HALF_SCORE = 33
STEP = timedelta(minutes=5)


def pixel(lat, lon):
    return (
        int((lon - WEST) / (EAST - WEST) * 940),
        int(
            (mercator(NORTH) - mercator(lat))
            / (mercator(NORTH) - mercator(SOUTH))
            * 940
        ),
    )


def load_mask(path, center):
    x, y = center
    with Image.open(path) as image:
        if (
            image.size != (940, 940)
            or image.mode != "P"
            or image.info.get("transparency") != 0
        ):
            raise ValueError(f"Unexpected radar format: {path.name}")
        region = image.crop(
            (x - HALF_INPUT, y - HALF_INPUT, x + HALF_INPUT, y + HALF_INPUT)
        )
        return (np.asarray(region) != 0).astype(np.uint8)


def velocity(before, current):
    margin = 10
    template = before[margin:-margin, margin:-margin]
    if template.max() == template.min() or current.max() == current.min():
        return 0, 0
    correlation = cv2.matchTemplate(current, template, cv2.TM_CCOEFF_NORMED)
    _, _, _, (x, y) = cv2.minMaxLoc(correlation)
    return x - margin, y - margin


def predictions(earlier, before, current, gx, gy):
    dx, dy = velocity(before, current)
    # Backward flow gives the source point to sample for each destination pixel.
    flow = cv2.calcOpticalFlowFarneback(
        current * 255, before * 255, None, 0.5, 3, 21, 3, 5, 1.2, 0
    )
    fx = np.clip(flow[gy, gx, 0], -10, 10)
    fy = np.clip(flow[gy, gx, 1], -10, 10)
    forward = dense_lucaskanade(np.stack((earlier, before, current)).astype(np.float32))
    forward = np.clip(forward, -10, 10).astype(np.float32)
    x, y = gx.astype(np.float32), gy.astype(np.float32)
    for lead in range(1, 13):
        vx, vy = (cv2.remap(v, x, y, cv2.INTER_LINEAR) for v in forward)
        x, y = x - vx, y - vy
        yield (
            current[gy, gx],
            current[gy - lead * dy, gx - lead * dx],
            current[
                np.rint(gy + lead * fy).astype(int), np.rint(gx + lead * fx).astype(int)
            ],
            current[np.rint(y).astype(int), np.rint(x).astype(int)],
        )


def update(scores, pred, obs):
    hits = int(np.count_nonzero(pred & obs))
    scores["hits"] += hits
    scores["misses"] += int(obs.sum()) - hits
    scores["false"] += int(pred.sum()) - hits
    scores["cases"] += 1
    # Full 9-pixel windows only, approximately 5 km across in the scoring area.
    p, o = [cv2.boxFilter(a, cv2.CV_32F, (9, 9))[4:-4, 4:-4] for a in (pred, obs)]
    scores["fss_error"] += float(((p - o) ** 2).sum())
    scores["fss_reference"] += float((p * p + o * o).sum())


def evaluate(folder, location, start, end):
    cv2.setNumThreads(1)
    times = [start + i * STEP for i in range((end - start) // STEP + 1)]
    files = {t: folder / t.strftime("%Y%m%d%H%M.png") for t in times}
    center = pixel(32.08, 34.78)
    home = pixel(location["latitude"], location["longitude"])
    hx, hy = [h - c + HALF_SCORE for h, c in zip(home, center)]
    if not (0 <= hx < 2 * HALF_SCORE and 0 <= hy < 2 * HALF_SCORE):
        raise ValueError("Home outside Tel Aviv scoring area")

    @lru_cache(maxsize=32)
    def frame(t):
        path = files.get(t)
        return load_mask(path, center) if path and path.is_file() else None

    scores = {m: {k: Counter() for k in LEADS} for m in METHODS}
    decisions = {m: Counter() for m in METHODS}
    seen_onsets = {m: {} for m in METHODS}
    daily_scores = {m: {} for m in METHODS}
    eligible_onsets = set()
    wet_days = Counter()
    dry_hour_windows = 0
    grid = np.arange(HALF_INPUT - HALF_SCORE, HALF_INPUT + HALF_SCORE)
    gx, gy = np.meshgrid(grid, grid)
    valid = [t for t in times if files[t].is_file()]
    wet_frames = 0
    observed_onsets = set()
    for t in valid:
        current = frame(t)
        cx, cy = HALF_INPUT - HALF_SCORE + hx, HALF_INPUT - HALF_SCORE + hy
        wet_frames += int(current[cy, cx])
        if current[gy, gx].any():
            wet_days[t.date().isoformat()] += 1
        before = frame(t - STEP)
        if before is None:
            continue
        if current[cy, cx] and not before[cy, cx]:
            observed_onsets.add(t)
        earlier = frame(t - 2 * STEP)
        if earlier is None:
            continue
        next_hour = [frame(t + i * STEP) for i in range(1, 13)]
        if all(a is None for a in next_hour):
            continue
        warns = [False] * len(METHODS)
        for i, fields in enumerate(predictions(earlier, before, current, gx, gy), 1):
            truth = next_hour[i - 1]
            for j, (method, pred) in enumerate(zip(METHODS, fields)):
                warns[j] |= bool(pred[hy, hx])
                if truth is not None and i in LEADS:
                    obs = truth[gy, gx]
                    update(scores[method][i], pred, obs)
                    if i == 3:
                        daily = daily_scores[method].setdefault(
                            t.date().isoformat(), Counter()
                        )
                        daily["hits"] += int((pred & obs).sum())
                        daily["union"] += int((pred | obs).sum())
        if current[cy, cx] or any(a is None for a in next_hour):
            continue
        first = next((i for i, a in enumerate(next_hour, 1) if a[cy, cx]), None)
        if first:
            eligible_onsets.add(t + first * STEP)
        dry_hour_windows += 1
        for method, warn in zip(METHODS, warns):
            decisions[method][
                ("hit" if first else "false") if warn else ("miss" if first else "dry")
            ] += 1
            if first and warn:
                onset = t + first * STEP
                seen_onsets[method][onset] = max(
                    seen_onsets[method].get(onset, 0), 5 * first
                )
    for lead_scores in scores.values():
        for counts in lead_scores.values():
            union = counts["hits"] + counts["misses"] + counts["false"]
            counts["CSI"] = counts["hits"] / union if union else None
            ref = counts["fss_reference"]
            counts["FSS"] = 1 - counts["fss_error"] / ref if ref else None
    return {
        "start": start.isoformat(),
        "end": end.isoformat(),
        "missing": [t.isoformat() for t in times if not files[t].is_file()],
        "daily_15min": daily_scores,
        "expected": len(times),
        "valid": len(valid),
        "home_wet": wet_frames,
        "observed_onsets": len(observed_onsets),
        "scores": scores,
        "home_windows": decisions,
        "eligible_onsets": len(eligible_onsets),
        "complete_dry_start_windows": dry_hour_windows,
        "area_wet_scans_by_date": wet_days,
        "unique_onsets_warned": {m: len(v) for m, v in seen_onsets.items()},
        "median_first_warning_minutes": {
            m: float(np.median(list(v.values()))) if v else None
            for m, v in seen_onsets.items()
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("start", type=datetime.fromisoformat)
    parser.add_argument("end", type=datetime.fromisoformat)
    args = parser.parse_args()
    private = Path(__file__).with_name(".location.json")
    print(
        json.dumps(
            evaluate(
                args.folder, json.loads(private.read_text()), args.start, args.end
            ),
            indent=2,
        )
    )
