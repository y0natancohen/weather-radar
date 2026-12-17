"""One radar-only score and paired uncertainty across issue horizons."""

import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256

import cv2
import numpy as np
import replay
from compare import DRAWS, SEED, WEIGHTS, fss_terms, summarize_totals
from fields import OVERLAP, SIZE
from radar_run import DIR, OUT, digest
from report import TARGETS
from splits import split

LEADS = tuple(map(str, TARGETS))
STEPS = tuple(TARGETS.values())
METRICS = ("fss", "central_csi", "core_csi")
MARGIN = 0.01
MIN_STORMS = 10


def mean_fss(rows):
    values = [rows[h]["fss"] for h in LEADS]
    if any(v is None for v in values):
        return None
    if not all(0 <= v <= 1 for v in values):
        raise ValueError("FSS outside [0, 1]")
    return sum(values) / len(LEADS)


def standings():
    leads = json.loads((DIR / "confirmation.json").read_text())["leads"]
    scores = {}
    for name in leads["15"]["scores"]:
        rows = {h: leads[h]["scores"][name] for h in LEADS}
        scores[name] = {
            "mean_fss": mean_fss(rows),
            "fss": {h: rows[h]["fss"] for h in LEADS},
        }
    return scores


def _issue(time, names):
    stats, _, _, _, forecast_hash = replay.issue(time, names, STEPS)
    return stats, forecast_hash


def schedule(data, window):
    groups, inventory = split(data, blocks={"evaluation": window})
    report = inventory["evaluation"]
    if not all(report["targets"][step - 1] for step in STEPS):
        raise ValueError("Every horizon needs an eligible forecast and target")
    return groups["evaluation"], report


def run_window(names, window, workers):
    """Stream paired forecasts into event totals, retaining no individual maps."""
    source = OUT / "index.json"
    raw = source.read_bytes()
    data = json.loads(raw)
    keys, inventory = schedule(data, window)
    totals = {}
    hashes = sha256()
    times = [data[key]["t"] for key in keys]
    times_present = {row["t"] for row in data.values() if "error" not in row}
    counts = np.zeros(len(LEADS), dtype=int)
    with ProcessPoolExecutor(
        workers, initializer=cv2.setNumThreads, initargs=(1,)
    ) as pool:
        forecasts = pool.map(partial(_issue, names=names), times, chunksize=16)
        for t, group, (stats, sha) in zip(times, keys.values(), forecasts, strict=True):
            hashes.update(sha.encode())
            if group not in totals:
                totals[group] = np.zeros((len(names), len(LEADS), SIZE))
            valid = np.array([t + step * 5 in times_present for step in STEPS])
            if (
                not np.isfinite(stats[:, valid]).all()
                or not np.isnan(stats[:, ~valid]).all()
            ):
                raise ValueError("Mismatched forecast coverage")
            totals[group][:, valid] += stats[:, valid]
            counts += valid
    if source.read_bytes() != raw:
        raise ValueError("Radar index changed during evaluation")
    evidence = {
        "index": digest(raw),
        "forecasts": hashes.hexdigest(),
        "split": inventory,
    }
    return totals, counts, evidence


def _gain(terms):
    # The same sampled storms contribute to every lead and both forecast methods.
    num, den = terms[..., 0], terms[..., 1]
    zones = np.divide(num, den, out=np.full_like(num, np.nan), where=den > 0)
    means = (zones @ WEIGHTS).mean(axis=-1)
    return means[..., 0] - means[..., 1]


def paired_mean(blocks):
    terms = fss_terms(blocks)
    n = len(terms)
    total = terms.sum(axis=0)
    leave = _gain(total - terms)
    rng = np.random.default_rng(SEED)
    chunk = max(1, 100000 // n)
    samples = np.empty(DRAWS)
    for start in range(0, DRAWS, chunk):
        k = min(chunk, DRAWS - start)
        draws = rng.integers(n, size=(k, n))
        samples[start : start + k] = _gain(terms[draws].sum(axis=1))
    valid = samples[np.isfinite(samples)]
    gain = _gain(total)
    return {
        "gain": float(gain) if np.isfinite(gain) else None,
        "ci95": np.quantile(valid, [0.025, 0.975]).tolist() if len(valid) else None,
        "valid_fraction": len(valid) / DRAWS,
        "worst_deletion": float(leave.min()) if np.isfinite(leave).all() else None,
    }


def assess(names, totals, counts):
    candidate, *references = names
    blocks = np.stack(list(totals.values()))
    if (
        blocks.shape != (len(totals), len(names), len(LEADS), SIZE)
        or not np.isfinite(blocks).all()
    ):
        raise ValueError("Expected complete grouped radar statistics")
    rows = blocks[..., OVERLAP].reshape(*blocks.shape[:3], 3, 2, 9)
    observed = rows[..., 0] + rows[..., 2]
    if not (observed == observed[:, :1]).all():
        raise ValueError("Unpaired observed fields")
    wet = (observed[:, 0, :, 0, :] > 0).all(axis=(1, 2))
    storms = sum(1 for key, on in zip(totals, wet) if on and key.startswith("storm"))
    failures = []
    if storms < MIN_STORMS:
        failures.append("insufficient observed storms")
    scores = {}
    for name, pooled in zip(names, blocks.sum(axis=0)):
        leads = {}
        for h, stats, n in zip(LEADS, pooled, counts, strict=True):
            metrics = summarize_totals(stats, n)
            leads[h] = {key: metrics[key] for key in METRICS}
        scores[name] = {"mean_fss": mean_fss(leads), "leads": leads}
    comparisons = {}
    for i, ref in enumerate(references, 1):
        pair = paired_mean(blocks[:, [0, i]])
        comparisons[ref] = pair
        if pair["gain"] is None or pair["gain"] < MARGIN:
            failures.append(f"{ref}: insufficient mean FSS gain")
        if (
            pair["valid_fraction"] < 0.95
            or pair["ci95"] is None
            or pair["ci95"][0] <= 0
        ):
            failures.append(f"{ref}: uncertain gain")
        if pair["worst_deletion"] is None or pair["worst_deletion"] <= 0:
            failures.append(f"{ref}: unstable under group deletion")
        for h in LEADS:
            for metric in METRICS:
                a, b = (scores[k]["leads"][h][metric] for k in (candidate, ref))
                if a is None or b is None or a < b - MARGIN:
                    failures.append(f"{ref}: +{h} {metric} undefined or degraded")
    return {
        "storms": storms,
        "origins": dict(zip(LEADS, map(int, counts))),
        "scores": scores,
        "comparisons": comparisons,
        "failures": failures,
    }
