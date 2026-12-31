"""Publish a shared, location-independent Tel Aviv forecast grid from IMS radar."""
import argparse
from datetime import UTC, datetime, timedelta
import fcntl
import io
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
from models import GRID
from serving import collect_sources as ims
import nowcast
import regional
import quarter
from predictor import COAST84, CONFIG, QUARTER
from calibration import HORIZONS
from geometry import OVERLAY
from source_store import SourceStore


MODEL = "regional_transitions_v3"
LIVE_HORIZONS = (0,) + HORIZONS


def spatial_mean(wet):
    axis = np.arange(-12, 13)
    weights = np.exp(-0.5 * (axis[:, None]**2 + axis[None, :]**2))
    weights /= weights.sum()
    # Reflect at the coverage boundary so an unobserved cell never counts as dry.
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(wet, 12, mode="reflect"), (25, 25))
    # Match the replay's row-major sum, including forecasts exactly at the cutoff.
    return np.sum(np.ascontiguousarray(windows * weights), axis=(-2, -1))


def build_grid(slot, frames, *, config=CONFIG):
    """Project each horizon at its own lead from the latest available scan."""
    steps = tuple((10 + horizon) // 5 for horizon in LIVE_HORIZONS)
    live.cv2.setNumThreads(1)
    shape = (2 * live.HALF_SCORE,) * 2
    if any(mask.any() for mask, _ in frames[-2:]):
        fields = live.features(frames, steps)
        growth = fields["combined"]
        rank = fields["rank"][0]
        persistence = fields["persistence"][0]
    else:
        fields = None
        growth = np.zeros((len(steps), *shape))
        rank = persistence = np.zeros(shape)
    if growth.shape != (len(steps), *shape) or not np.isfinite(growth).all():
        raise ValueError("Invalid radar projection")
    motion_leads = tuple(range(5, 61, 5)) if config["predictor"] == COAST84 else regional.motion.LEADS
    future, base, motion, context = regional.predict_grid(frames, fields, leads=motion_leads)
    # The approved matched blend depends on the original Phase 64 radar expert.
    px, py = live.pixel(*live.COAST)
    station30 = float(base[30][0][py - live.CENTER[1] + 31, px - live.CENTER[0] + 31])
    issue = int(slot.timestamp())
    # Reserve the same two-cell margin as the point forecaster.
    growth = growth[:, 2:-2, 2:-2].astype(float)
    # Measure echoes in the fixed neighborhood before motion moves them away.
    cells = np.ix_(GRID[2:-2], GRID[2:-2])
    local = [live.cv2.blur(frame[1], (3, 3))[cells].astype(float) for frame in frames[-1:-3:-1]]
    wet, shares = nowcast.predict(growth[0], rank[2:-2, 2:-2], persistence[2:-2, 2:-2], *local)
    wet = spatial_mean(wet)
    leads = [dict(minutes=0, target_time=issue, experimental=True,
                  wet_shares=shares.tolist(), wet_probability=wet.tolist())]
    for horizon in HORIZONS:
        wet, shares = future[horizon]
        leads.append(dict(minutes=horizon, target_time=issue + 60*horizon,
                          experimental=horizon != 15, wet_shares=shares.tolist(),
                          wet_probability=wet.tolist()))
    size = shape[0] - 4
    result = dict(version=1, model=MODEL, station_radar_30=station30, issue_time=issue, scan_time=issue-600, generated_at=int(time.time()),
                grid=dict(width=size, height=size, x0=live.CENTER[0]-live.HALF_SCORE+2,
                          y0=live.CENTER[1]-live.HALF_SCORE+2, **OVERLAY),
                leads=leads, motion=motion)
    if config["predictor"] in (QUARTER, COAST84):
        x, y = px - result["grid"]["x0"], py - result["grid"]["y0"]
        result["station_rate"] = quarter.predict(context, x, y)
        if config["predictor"] == COAST84:
            result["coast_motion"] = [motion.pop(str(h))[y][x] for h in HORIZONS]
    return result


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


def check_revision(snapshot):
    if (snapshot["model"] != MODEL
            or ("station_rate" in snapshot) != (CONFIG["predictor"] in (QUARTER, COAST84))
            or ("coast_motion" in snapshot) != (CONFIG["predictor"] == COAST84)):
        raise ValueError("Grid already issued by another revision")


def direct_frames(root, slot, deadline, unavailable, *, current):
    schedule = live.frame_schedule(slot)
    # A negative marker can expire while the other scans download. Retry only on a new tick.
    for stamp, _ in schedule:
        if stamp in unavailable:
            raise live.RadarUnavailable(f"Scan {stamp.isoformat()} failed in this refresh")
    frames = []
    failures = []
    for stamp, name in schedule:
        try:
            body = ims.direct_radar(root, int(stamp.timestamp()), name, deadline)
        except (ims.DataUnavailable, ims.ScanDeferred) as exc:
            unavailable.add(stamp)
            if not current:
                raise
            # A correction can arrive on the final tick, after another scan stops responding.
            failures.append(str(exc))
            continue
        frames.append(live.decode_frame(io.BytesIO(body), name))
    if failures:
        raise live.RadarUnavailable("; ".join(failures))
    return frames


def refresh(path, source_cache=None):
    """Return the issue time of the latest complete grid, preserving older data on failure."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_name(path.name + ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        store = SourceStore(source_cache) if source_cache is not None else None
        now = datetime.now(UTC)
        latest = now.replace(minute=now.minute//5*5, second=0, microsecond=0)
        previous = json.loads(path.read_bytes()) if path.exists() else None
        prior_issue = previous["issue_time"] if previous is not None else None
        deadline = min(now.timestamp() + 50, latest.timestamp() + 300)
        unavailable = set()
        for n in range(3):
            slot = latest - timedelta(minutes=5*n)
            issue = int(slot.timestamp())
            if prior_issue == issue:
                check_revision(previous)
                return prior_issue
            if prior_issue is not None and prior_issue > issue:
                raise ValueError("Stored grid is ahead of the current clock")
            if store is not None:
                prior = store.get_issue("grid", issue)
                if prior is not None:
                    check_revision(prior)
                    write_snapshot(path, prior)
                    return issue
            try:
                if store is None:
                    frames = direct_frames(path.parent / "sources", slot, deadline, unavailable, current=n == 0)
                else:
                    frames, manifest = live.cached_frames(store, slot)
            except (live.RadarUnavailable, ims.CollectionError) as exc:
                if store is not None:
                    store.record_skip("grid", issue, "missing_or_invalid_radar")
                logging.warning("IMS radar unavailable for %s: %s", slot.isoformat(), exc)
                continue
            except ValueError:
                if store is not None:
                    store.record_skip("grid", issue, "invalid_radar")
                raise
            snapshot = build_grid(slot, frames)
            snapshot["published_at"] = int(time.time())
            if snapshot["published_at"] >= issue + 15 * 60:
                if store is not None:
                    store.record_skip("grid", issue, "deadline")
                raise TimeoutError("The +15 minute target has already passed")
            if store is not None:
                version = {COAST84: "regional-grid-coast84", QUARTER: "regional-grid-quarter82",
                           "station_grid_v7": "regional-grid-v7"}[CONFIG["predictor"]]
                snapshot["inputs"] = {"as_of": issue, "radar": manifest, "feature_version": version}
                snapshot = store.save_issue("grid", issue, snapshot)
                check_revision(snapshot)
            write_snapshot(path, snapshot)
            return issue
    raise live.RadarUnavailable("No usable IMS radar sequence for the last three issue times")


def main():
    logging.basicConfig()
    ims.logger.setLevel(logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-cache", type=Path)
    args = parser.parse_args()
    print(datetime.fromtimestamp(refresh(args.output, args.source_cache), UTC).isoformat())


if __name__ == "__main__":
    main()
