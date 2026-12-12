"""Frozen Tel Aviv Coast binary rain champion for prepared phase 47 inputs."""

import hashlib
import json
import math
from pathlib import Path

FIT = (
    Path(__file__).resolve().parents[1]
    / "research/47-gauge-fusion/coast-correction-fit.json"
)
DIGEST = "709f66c26bf8d53fd8dbdcfd079a9121fd5cc889b3011ffa6ed0c65d0fd4b14c"
MODEL = "coast_phase43_all_source_correction"


def load_model():
    raw = FIT.read_bytes()
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("Coast champion parameter checksum mismatch")
    return json.loads(raw)


def logit(p, epsilon):
    bounded = max(epsilon, min(1 - epsilon, p))
    return math.log(bounded / (1 - bounded))


def finite_number(value):
    return type(value) in (int, float) and -1e308 <= value <= 1e308


def predict(fit, lead_minutes, reference_wet_probability, active, features):
    if type(lead_minutes) is not int or lead_minutes not in fit["leads"]:
        raise ValueError("Expected a Coast forecast lead of 15, 30 or 60 minutes")
    p = reference_wet_probability
    if not finite_number(p) or not 0 <= p <= 1 or type(active) is not bool:
        raise ValueError(
            "Expected a finite phase 43 wet probability and a Boolean active gate"
        )
    # The model was trained on a float32 Coast panel; these are its exact location values.
    fixed = {
        "base_lead": lead_minutes,
        "base_lat": 32.05799865722656,
        "base_lon": 34.7588005065918,
    }
    if not isinstance(features, dict) or set(features) - (
        set(fit["fields"]) - set(fixed)
    ):
        raise ValueError("Expected named phase 47 weather features")
    if any(v is not None and not finite_number(v) for v in features.values()):
        raise ValueError("Weather features must be finite numbers or null")
    if active:
        observed = dict(features, **fixed)
        values = [observed.get(name) for name in fit["fields"]]
        design = (
            [1.0]
            + values
            + [float(v is None) for v in values]
            + [logit(p, 0.001), lead_minutes / 60.0]
        )
        # Missing values were zeroed after standardization. Their indicator columns carry that information.
        residual = sum(
            w * max(-8, min(8, (v - m) / s))
            for v, m, s, w in zip(
                design, fit["mean"], fit["scale"], fit["coefficients"]
            )
            if v is not None
        )
        adjusted = 1 / (1 + math.exp(-(logit(p, 0.000001) + residual)))
        p += fit["weight"] * (adjusted - p)
    return {
        "model": MODEL,
        "lock_sha256": DIGEST,
        "station": "coast",
        "lead_minutes": lead_minutes,
        "wet_probability": p,
        "correction_applied": active,
    }
