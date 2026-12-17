"""Frozen phase 51 challenger for phase 50's receipt-timed Coast input packet."""

from __future__ import annotations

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
        if type(active[lead]) is not bool or type(base) not in (int, float) or not 0 <= base <= 1:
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


def input_health(snapshot: dict, features: dict, fit: dict) -> dict:
    health = snapshot.get("input_health", {"gaps": []})
    names = [f"{group}.{field}" for group, fields in auxiliary.GROUPS.items() for field in fields]
    missing = {}
    zero_weight = []
    for lead in ("15", "30", "60"):
        values = [v for group in auxiliary.GROUPS for v in features[lead][group]]
        missing[lead] = [name for name, v in zip(names, values, strict=True) if v is None]
    # Both the numerical column and its presence indicator can influence the log odds.
    for i, name in enumerate(names, 2):
        if all(fit[h][i] == fit[h][i + len(names)] == 0 for h in missing):
            zero_weight.append(name)
    unavailable = sorted({name for fields in missing.values() for name in fields})
    return {**health, "gaps": [*health["gaps"], *unavailable],
            "missing_by_lead": missing, "zero_weight": zero_weight}


def production_forecast(snapshot, cache):
    issue = snapshot["issue_time"]
    if snapshot["model"] != auxiliary.CHAMPION:
        raise ValueError("Expected the Phase 49 Coast forecast")
    metadata = {"fit_sha256": FIT_SHA256, "input_as_of": issue}
    if not (cache / "sources.sqlite3").is_file():
        health = snapshot.get("input_health", {"gaps": []})
        return dict(snapshot, phase51=dict(metadata, fallback_reason="auxiliary_cache_missing"),
                    input_health={**health, "gaps": [*health["gaps"], "auxiliary_cache_missing"]})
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
    fit = load_fit()
    corrected = forecast(packet, active, fit, full_strength=True)
    return dict(
        snapshot, model=MODEL, input_health=input_health(snapshot, features, fit),
        leads=[
            dict(row, model=MODEL, lock_sha256=FIT_SHA256,
                 wet_probability=corrected[str(row["lead_minutes"])])
            for row in leads
        ],
        phase51=dict(metadata, packet=packet, active=active, input_revisions=revisions,
                     baseline_lock_sha256=leads[0]["lock_sha256"]),
    )
