"""Acquire causal Coast forecasts and independently verify their future observations."""
from datetime import UTC, datetime, timedelta
from functools import lru_cache
import hashlib
import json
import logging
from pathlib import Path
import sys

import numpy as np
from scipy.special import softmax

RESEARCH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RESEARCH/"38-forward"))
import live_gauge
import live_inputs as radar

sys.path[:0] = [str(RESEARCH/"42-centered"), str(RESEARCH/"43-peak")]
import trials
import motion
from ground_truth import labels

LEADS = (15, 30, 60)
STEPS = tuple((10+h)//5 for h in LEADS)
REFERENCE = "91f45db0c1a6e53676ab965b49d2d567e1deedf88122740b3961a558b9a0621b"
CANDIDATE = "4dc004c0626406bed54ef0e9d80ef1b8a31947bb363f8dda5d7b1166f620169e"
MODELS = {"reference": "phase43.specialist_blend."+REFERENCE,
          "candidate": "phase44.strength."+CANDIDATE}
LATTICE = motion.LATTICE


def point(location, half):
    col, row = radar.pixel(*location)
    return row-radar.CENTER[1]+half, col-radar.CENTER[0]+half


def echoes(grid, threshold):
    return {name: bool(grid[point(loc, grid.shape[0]//2)] >= threshold)
            for name, loc in LATTICE.items()}


@lru_cache(maxsize=1)
def locks():
    def read(path, expected):
        raw = (RESEARCH/path).read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f"Frozen coefficients changed at {path}")
        return json.loads(raw)
    base = read("43-peak/selection.json", REFERENCE)
    strength = read("44-spatial/lock.json", CANDIDATE)
    return base["parameters"], strength["fits"]


def distributions(h, row, rank):
    params, fits = locks()
    def branch(name):
        mu, sd, b = map(np.asarray, params[str((h, name))])
        design = (trials.features(np.asarray([row]), h, name)-mu)/sd
        return softmax(design @ b[1:]+b[0], axis=1)[0]
    reference = (branch("nonlinear")+branch("interaction"))/2
    candidate = softmax(np.log(reference)+rank*np.asarray(fits[str(h)]["strength"])[0])
    for p in (reference, candidate):
        if p.shape != (5,) or not (p >= 0).all() or not np.isclose(p.sum(), 1):
            raise ValueError("Invalid locked probability distribution")
    return reference, candidate


def motion_forecasts(frames, gauge):
    result = {}
    y, x = point(radar.COAST, radar.HALF_SCORE)
    specs = (("full_blur4_strength", "full", 4, True), ("speed_mix_blur2", "blend", 2, False))
    for key, mode, blur, strength in specs:
        growth, coverage, rank = motion.project60(frames, mode, blur)
        row = [float(growth[y,x]), float(coverage[y,x]), float(growth[y-2:y+3,x-2:x+3].max()), *gauge]
        ref, candidate = distributions(60, row, float(rank[y,x]))
        result[key] = dict(probabilities=(candidate if strength else ref).tolist(), echo=echoes(coverage, .30))
    return result


def forecast(frames, gauge):
    radar.cv2.setNumThreads(1)
    fields = radar.features(frames, STEPS) if any(m.any() for m, _ in frames) else None
    y, x = point(radar.COAST, radar.HALF_SCORE)
    lead_predictions, input_rows = {}, {}
    for i, h in enumerate(LEADS):
        growth = live = nearby = rank = 0.
        if fields is not None:
            combined = fields["combined"][i]
            growth, live, nearby, rank = map(float, (combined[y, x], fields["live"][i, y, x],
                combined[y-2:y+3, x-2:x+3].max(), fields["rank"][i, y, x]))
        row = [growth, live, nearby, *gauge]
        ref, candidate = distributions(h, row, rank)
        lead_predictions[str(h)] = dict(reference=ref.tolist(), candidate=candidate.tolist(),
            active=bool(max(growth, live, nearby)>0 or gauge[1]>0 or gauge[3]>0))
        input_rows[str(h)] = dict(radar=[growth, live, nearby], rank=rank)
    repeat = echoes(frames[-1][0], .5)
    full = echoes(fields["live"][-1], .5) if fields is not None else dict(repeat)
    return lead_predictions, input_rows, dict(repeat_last_echo=repeat, full_advection=full)


def predict(slot):
    schedule = radar.frame_schedule(slot)
    if slot > datetime.now(UTC):
        raise ValueError("Cannot issue a forecast before its clock slot")
    loaded = [radar.load_frame(stamp, path) for stamp, path in schedule]
    minute = int(slot.timestamp())//60
    readings, gauge_receipt = live_gauge.fetch(minute-79, minute-20)
    gauge = live_gauge.features(readings, minute)
    frames = [frame for frame, _ in loaded]
    leads, rows, echo = forecast(frames, gauge)
    return dict(models=MODELS.copy(), leads=leads, echo60=echo, motion60=motion_forecasts(frames, gauge),
                receipts=dict(radar=[r for _, r in loaded], gauge=gauge_receipt,
                              gauge_features=gauge, radar_features=rows))


def eligible(target_times, delay):
    now = datetime.now(UTC).timestamp()
    targets = set(target_times)
    if any(type(t) is not int or t % 60 for t in targets):
        raise ValueError("Targets must be UTC epoch seconds on minute boundaries")
    return sorted(t for t in targets if t+delay <= now)


def observations(target_times):
    pending = eligible(target_times, 360)
    result = {}
    while pending:
        start = pending[0]
        split = next((i for i, t in enumerate(pending) if t-start > 120*60), len(pending))
        batch, pending = pending[:split], pending[split:]
        data, receipt = live_gauge.fetch(start//60-4, batch[-1]//60+5)
        for t in batch:
            window = range(t//60-4, t//60+6)
            if all(m in data for m in window):
                values = [data[m] for m in window]
                label = int(labels(values, [4])[0])
                if label < 0:
                    raise ValueError("Invalid gauge window")
                result[t] = label, dict(source=receipt, first_minute=window.start, mm=values)
    return result


def echo_observations(target_times):
    result = {}
    for t in eligible(target_times, 0):
        target = datetime.fromtimestamp(t, UTC)
        try:
            stamp, path = radar.frame_schedule(target+timedelta(minutes=10))[-1]
            (mask, _), receipt = radar.load_frame(stamp, path)
        except radar.RadarUnavailable as exc:
            logging.warning("Pending radar verification at %s: %s", target.isoformat(), exc)
            continue
        result[t] = echoes(mask, .5), receipt
    return result
