"""Apply the receipt-timed spatial policy to a complete Phase 51 forecast."""

import hashlib
from pathlib import Path

import coast_spatial
from challenger import FIT_SHA256, MODEL
from research.models import cv2, image_fields
from serving.source_store import SourceStore

# The correction has no separate fit. Its source pins both radar fits and the blend.
LOCK_SHA256 = hashlib.sha256(Path(coast_spatial.__file__).read_bytes()).hexdigest()


def motion_forecast(snapshot: dict, cache: Path) -> dict:
    issue = snapshot["issue_time"]
    leads = snapshot["leads"]
    if (snapshot["model"] != MODEL or snapshot["phase51"]["input_as_of"] != issue
            or snapshot["phase51"]["fit_sha256"] != FIT_SHA256
            or tuple(row["lead_minutes"] for row in leads) != coast_spatial.LEADS
            or any(row["model"] != MODEL or type(row["wet_probability"]) not in (int, float)
                   or not 0 <= row["wet_probability"] <= 1 for row in leads)):
        raise ValueError("Expected a complete Phase 51 forecast for this issue")

    store = SourceStore(cache)
    available = {
        row.observed for row in store.rows("radar", issue - 40 * 60, issue - 10 * 60, issue)
        if row.key == "ims"
    }
    extra, stamps = coast_spatial.sequence(issue, available)
    base = [row["wet_probability"] for row in leads]
    health = snapshot["input_health"]
    motion = dict(input_as_of=issue, phase51_probabilities=base)
    if stamps:
        tiles = store.radar_tiles(stamps, issue)
        cv2.setNumThreads(1)
        frames = [image_fields(path) for path, _ in tiles]
        patches, velocity = coast_spatial.project_frames(frames, extra)
        values = coast_spatial.predict(base, patches, velocity)
        motion["radar"] = [dict(observed=t, sha256=digest)
                           for t, (_, digest) in zip(stamps, tiles, strict=True)]
    else:
        # The decision fit includes these unchanged probabilities under the motion policy.
        values = base
        motion["fallback_reason"] = "no_timely_radar_sequence"
        health = dict(health, gaps=[*health["gaps"], motion["fallback_reason"]])

    return dict(
        snapshot, model=coast_spatial.MODEL, motion=motion, input_health=health,
        leads=[dict(row, model=coast_spatial.MODEL, lock_sha256=LOCK_SHA256, wet_probability=float(p))
               for row, p in zip(leads, values, strict=True)],
    )
