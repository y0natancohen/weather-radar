"""Publish a shared, location-independent Tel Aviv forecast grid from IMS radar."""
import argparse
from datetime import UTC, datetime, timedelta
import fcntl
import json
import logging
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research/38-forward"))
import live_inputs as live
from champion import load_model
from rain import EAST, NORTH, SOUTH, WEST

HORIZONS = (15, 30, 60)
# Twice the smoothed conditional counts obtained from phase 32 old_training()
# with the measurable five-class labels. Its per-class half count is preserved.
EXPERIMENTAL_WET_COUNTS = {30: (87, 65, 209, 193), 60: (87, 65, 213, 199)}


def build_grid(slot, frames):
    """Project each horizon at its own lead from the latest available scan."""
    steps = tuple((10 + horizon) // 5 for horizon in HORIZONS)
    live.cv2.setNumThreads(1)
    shape = (2 * live.HALF_SCORE,) * 2
    if any(mask.any() for mask, _ in frames[-2:]):
        growth = live.features(frames, steps)["combined"]
    else:
        growth = np.zeros((len(steps), *shape))
    if growth.shape != (len(steps), *shape) or not np.isfinite(growth).all():
        raise ValueError("Invalid radar projection")
    champion_coeff, champion_shares = load_model()
    archive = json.loads((ROOT / "research/32-maximum/model.json").read_bytes())
    issue = int(slot.timestamp())
    leads = []
    for horizon, field in zip(HORIZONS, growth, strict=True):
        if horizon == 15:
            coeff, shares = champion_coeff, champion_shares
        else:
            coeff = archive["growth_coefficients"][str(horizon)]
            counts = EXPERIMENTAL_WET_COUNTS[horizon]
            shares = [n / sum(counts) for n in counts]
        # Match the two-cell neighborhood margin used in the point forecaster.
        wet = live.compare.study.prior.growth_probability(field[2:-2, 2:-2].astype(float), coeff)
        leads.append(dict(minutes=horizon, target_time=issue + 60*horizon,
                          experimental=horizon != 15, wet_shares=shares,
                          wet_probability=wet.tolist()))
    size = shape[0] - 4
    return dict(version=1, issue_time=issue, scan_time=issue-600, generated_at=int(time.time()),
                grid=dict(width=size, height=size, x0=live.CENTER[0]-live.HALF_SCORE+2,
                          y0=live.CENTER[1]-live.HALF_SCORE+2, image_size=940,
                          west=WEST, east=EAST, south=SOUTH, north=NORTH),
                leads=leads)


def write_snapshot(path, snapshot):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            json.dump(snapshot, stream, separators=(",", ":"), allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def refresh(path):
    """Return the issue time of the latest complete grid, preserving older data on failure."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_name(path.name + ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        now = datetime.now(UTC)
        latest = now.replace(minute=now.minute//5*5, second=0, microsecond=0)
        prior_issue = json.loads(path.read_bytes())["issue_time"] if path.exists() else None
        for n in range(3):
            slot = latest - timedelta(minutes=5*n)
            issue = int(slot.timestamp())
            if prior_issue == issue:
                return prior_issue
            if prior_issue is not None and prior_issue > issue:
                raise ValueError("Stored grid is ahead of the current clock")
            try:
                frames = [live.load_frame(t, p)[0] for t, p in live.frame_schedule(slot)]
            except live.RadarUnavailable as exc:
                logging.warning("IMS radar unavailable for %s: %s", slot.isoformat(), exc)
                continue
            snapshot = build_grid(slot, frames)
            if snapshot["generated_at"] >= snapshot["leads"][0]["target_time"]:
                raise TimeoutError("The earliest target has already passed")
            write_snapshot(path, snapshot)
            return issue
    raise live.RadarUnavailable("No usable IMS radar sequence for the last three issue times")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(datetime.fromtimestamp(refresh(args.output), UTC).isoformat())


if __name__ == "__main__":
    main()
