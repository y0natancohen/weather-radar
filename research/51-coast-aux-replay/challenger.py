"""Frozen phase 51 challenger for phase 50's receipt-timed Coast input packet."""

import hashlib
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "50-live-inputs"), str(HERE.parents[1] / "serving")]
import auxiliary
from source_store import SourceStore


FIT_SHA256 = "398754e6c914ae81ccc19073b0bbadc5d15bf1a77c5e6985c19a0ce345f19c43"
MODEL = "coast_phase51_full_strength"


def forecast(packet, active, fit, *, full_strength=False):
    if packet["champion"]["model"] != auxiliary.CHAMPION:
        raise ValueError("Mismatched Coast champion")
    result = {}
    for lead in ("15", "30", "60"):
        base = packet["champion"]["probability"][lead]
        if type(active[lead]) is not bool or not 0 <= base <= 1:
            raise ValueError("Invalid issue packet")
        if active[lead]:
            offset, x = auxiliary.design(packet, lead, tuple(auxiliary.GROUPS))
            correction = sum(v * w for v, w in zip(x, fit[lead], strict=True))
            updated = float(auxiliary.expit(offset + correction))
            if not math.isfinite(updated):
                raise ValueError("Nonfinite weather correction")
            result[lead] = updated if full_strength else (base + updated) / 2
        else:
            result[lead] = base
    return result


def load_fit():
    raw = (HERE / "fit.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != FIT_SHA256:
        raise ValueError("Phase 51 fit checksum mismatch")
    return json.loads(raw)["full"]


def production_forecast(snapshot, cache):
    issue = snapshot["issue_time"]
    if snapshot["model"] != auxiliary.CHAMPION:
        raise ValueError("Expected the Phase 49 Coast forecast")
    metadata = {"fit_sha256": FIT_SHA256, "input_as_of": issue}
    if not (cache / "sources.sqlite3").is_file():
        return dict(snapshot, phase51=dict(metadata, fallback_reason="auxiliary_cache_missing"))
    features, revisions = auxiliary.features(SourceStore(cache), issue)
    leads = snapshot["leads"]
    active = {str(row["lead_minutes"]): row["active"] for row in leads}
    packet = {
        "champion": {
            "model": snapshot["model"],
            "probability": {str(row["lead_minutes"]): row["wet_probability"] for row in leads},
        },
        "features": features,
    }
    corrected = forecast(packet, active, load_fit(), full_strength=True)
    return dict(
        snapshot, model=MODEL,
        leads=[
            dict(row, model=MODEL, lock_sha256=FIT_SHA256,
                 wet_probability=corrected[str(row["lead_minutes"])])
            for row in leads
        ],
        phase51=dict(metadata, packet=packet, active=active, input_revisions=revisions,
                     baseline_lock_sha256=leads[0]["lock_sha256"]),
    )
