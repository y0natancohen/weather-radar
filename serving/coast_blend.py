"""Serve the frozen learned Coast blend on the Jetson's standard Python runtime."""

import gzip
import hashlib
import json
import math
import struct
from pathlib import Path

import coast_binary

FIT = (
    Path(__file__).resolve().parents[1]
    / "research/49-coast-combinations/coast-blend.json.gz"
)
DIGEST = "9effbd898741d35bef88a37d9ece29c1a74741c6c76a261c5b87f96623c4a20a"
MODEL = "coast_learned_eight_group_blend"


def load_model():
    raw = FIT.read_bytes()
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("Coast blend checksum mismatch")
    return json.loads(gzip.decompress(raw))


def sigmoid(x):
    return 1 / (1 + math.exp(-x)) if x >= 0 else math.exp(x) / (1 + math.exp(x))


def tree_value(model, values):
    total = model["intercept"]
    for tree in model["trees"]:
        node = tree[0]
        while len(node) > 1:
            col, threshold, left, right, missing_left = node
            value = values[col]
            take_left = missing_left if value is None else value <= threshold
            node = tree[left if take_left else right]
        total += node[0]
    return max(0, min(1, total)) if model["regression"] else sigmoid(total)


def dot(weights, values):
    return sum(w * v for w, v in zip(weights, values))


def neural_value(model, values):
    x = [0 if v is None else v for v in values] + [v is None for v in values]
    z = [
        max(-8, min(8, (v - m) / s))
        for v, m, s in zip(x, model["mean"], model["scale"])
    ]
    probabilities = []
    for weights, bias, output, intercept in model["nets"]:
        hidden = [max(0, dot(w, z) + b) for w, b in zip(weights, bias)]
        probabilities.append(sigmoid(dot(output, hidden) + intercept))
    return sum(probabilities) / len(probabilities)


def float32(value):
    if value is None:
        return None
    if not coast_binary.finite_number(value) or abs(value) > 3.4028234663852886e38:
        raise ValueError("Expected a finite float32 feature or null")
    return struct.unpack("f", struct.pack("f", value))[0]


def prepare_views(fields, features, lead, subsets):
    full = {k: float32(v) for k, v in features.items()}
    full.update(base_lead=lead, base_lat=32.05799865722656, base_lon=34.7588005065918)
    masks = {"without_coast_surface": ("surface_",), "kfar_peers": ("peer_", "geom_")}
    if not isinstance(subsets, dict) or set(subsets) != set(masks):
        raise ValueError("Expected without_coast_surface and kfar_peers in subsets")
    overrides = {}
    for name, prefix in masks.items():
        keys = [k for k in fields if k.startswith(prefix)]
        packet = subsets.get(name, {})
        if not isinstance(packet, dict) or set(packet) - set(keys):
            raise ValueError("Invalid fields in " + name)
        overrides[name] = {k: float32(packet.get(k)) for k in keys}
    hidden = {k: v for k, v in full.items() if not k.startswith("local_")}
    hidden.update(overrides["without_coast_surface"])
    no_gauges = {
        k: v for k, v in hidden.items() if not k.startswith(("peer_", "geom_"))
    }
    donor = dict(no_gauges, **overrides["kfar_peers"])
    return {
        "full": full,
        "local_hidden": hidden,
        "no_gauges": no_gauges,
        "named_donor": donor,
        "relative": full,
    }


def expert_predictions(model, views):
    scores = {}
    for key, expert in model["experts"].items():
        if "nets" in expert:
            scores[key] = neural_value(
                expert, [views["full"].get(k) for k in expert["fields"]]
            )
        else:
            view = views[expert["view"]]
            scores[key] = tree_value(expert, [view.get(k) for k in expert["fields"]])
    return scores


def predict(
    model,
    anchor,
    lead_minutes,
    reference_wet_probability,
    active,
    features,
    subsets=None,
):
    result = coast_binary.predict(
        anchor, lead_minutes, reference_wet_probability, active, features
    )
    if subsets is None:
        if active:
            result["fallback_reason"] = "missing_station_subsets"
        return result
    views = prepare_views(anchor["fields"], features, lead_minutes, subsets)
    if active:
        p = result["wet_probability"]
        scores = expert_predictions(model, views)
        offset = coast_binary.logit(p, 0.00001)
        x = [lead_minutes == 30, lead_minutes == 60, offset]
        for members in model["groups"]:
            x.append(sum(scores[k] for k in members) / len(members) - p)
        fit = model["fit"]
        z = [1] + [(v - m) / s for v, m, s in zip(x, fit["mean"], fit["sd"])]
        adjustment = max(-1, min(1, dot(z, fit["coefficients"])))
        result["wet_probability"] = sigmoid(offset + adjustment)
    result.update(model=MODEL, lock_sha256=DIGEST)
    return result
