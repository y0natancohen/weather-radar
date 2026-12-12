# Reproduce the evaluation

From the repository root, restore the research script with the command below, then follow the command in the findings. The script is included verbatim for audit.

~~~sh
sed -n '/^```python$/,/^```$/p' research/54-municipal-residuals/REPLAY.md | sed '1d;$d' > research/54-municipal-residuals/run.py
~~~

```python
"""Replay a wind-transported municipal gauge–radar discrepancy correction."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import expit, logit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "51-coast-aux-replay"))
import replay as phase51

sys.path.insert(0, str(HERE.parent / "48-source-roles"))
import e09
from common import CORE, Network, assemble, fit, predict, summary
from panel import CLOCK, index, minute

EDGES = np.array([0, 0.25, 0.5, 0.75])
LEADS = (15, 30, 60)


def donor_calibration(network, officials):
    starts = index(minute("2025-01-01"))
    stop = index(minute("2026-01-01"))
    indices = np.arange(starts + 2, stop)
    near = network.data["radar"][:, :, 0]
    counts = np.zeros(5, dtype=int)
    wet = np.zeros(5, dtype=int)
    for site in officials:
        coverage = (near[indices, site] + near[indices - 1, site]) / 2
        rain = network.labels[site, 10][indices]
        valid = np.isfinite(coverage) & np.isfinite(rain)
        bucket = np.searchsorted(EDGES, coverage[valid])
        counts += np.bincount(bucket, minlength=5)
        wet += np.bincount(bucket[rain[valid] > 0], minlength=5)
    rate = wet.sum() / counts.sum()
    return {
        "intervals": counts.tolist(),
        "wet": wet.tolist(),
        "wet_frequency": float(rate),
        "radar_probability": ((wet + rate) / (counts + 1)).tolist(),
    }


def transported(network, rows, donors, calibration):
    data = network.data
    n = len(rows)
    i, target, lead = rows[:, :3].T
    cutoff = i - 6
    wind_index = cutoff - (CLOCK[cutoff] % 10) // 5
    coast = network.sites.index("coast")
    speed = data["surface"][wind_index, coast, 1]
    bearing = np.deg2rad(data["surface"][wind_index, coast, 2])
    valid_wind = np.isfinite(speed) & (speed >= 0) & np.isfinite(bearing)
    dry_control = np.zeros(n)
    discrepancy = np.zeros(n)
    denominator = np.ones(n)
    donor_count = np.zeros(n, dtype=int)
    probabilities = np.asarray(calibration["radar_probability"])
    for donor in donors:
        if data["steps"][donor] != 10:
            raise ValueError("Municipal donor interval must be ten minutes")
        end = cutoff.copy()
        def observations(end):
            coverage = (data["radar"][end, donor, 0] + data["radar"][end - 1, donor, 0]) / 2
            return data["rain"][end, donor], coverage

        rain, radar = observations(end)
        end -= (~(np.isfinite(rain) & np.isfinite(radar))).astype(int)
        rain, radar = observations(end)
        eligible = valid_wind & (target != donor) & np.isfinite(rain) & np.isfinite(radar)
        dy, dx = ((data["xy"][target] - data["xy"][donor]) * [111, 94]).T
        travel = speed * (lead + (i - end) * 5 + 5) * 0.06
        dy = dy + travel * np.cos(bearing)
        dx = dx + travel * np.sin(bearing)
        weight = np.where(eligible, np.exp(-(dx**2 + dy**2) / (2 * 8**2)), 0)
        wet = (rain > 0).astype(float)
        expected = probabilities[np.searchsorted(EDGES, radar)]
        denominator += weight
        dry_control += weight * (wet - calibration["wet_frequency"])
        discrepancy += weight * (wet - expected)
        donor_count += eligible
    return dry_control / denominator, discrepancy / denominator, donor_count


def evaluate(network, rows, baseline, donors, calibration):
    control, residual, donor_count = transported(network, rows, donors, calibration)
    arms = {"baseline": baseline}
    for name, adjustment in (("transported_gauges", control), ("transported_residual", residual)):
        values = baseline.astype(float).copy()
        changed = adjustment != 0
        values[changed] = expit(logit(values[changed]) + adjustment[changed])
        arms[name] = values
    stats = {}
    for name, values in arms.items():
        stats[name] = summary(rows, values)
        calls = values >= 0.30
        wet = rows[:, 3].astype(bool)
        stats[name]["alert_counts"] = {}
        for h in LEADS:
            keep = rows[:, 2] == h
            stats[name]["alert_counts"][str(h)] = {
                "hits": int((keep & calls & wet).sum()),
                "misses": int((keep & ~calls & wet).sum()),
                "false_alarms": int((keep & calls & ~wet).sum()),
                "correct_dry": int((keep & ~calls & ~wet).sum()),
            }
    return {
        "usable_donor_and_wind": int((donor_count > 0).sum()),
        "usable_donor_and_wind_wet": int(((donor_count > 0) & (rows[:, 3] > 0)).sum()),
        "arms": stats,
    }


def municipal_baseline(network, officials, city):
    hidden = tuple(i for i in range(len(network.sites)) if i not in officials)
    personal = tuple(i for i in hidden if i not in city)
    x, names, rows = assemble(network, "train", officials, hidden, "mixed")
    model = fit(x, names, rows, "radar_network")
    x, names, rows = assemble(network, "city", city, personal, "hidden")
    values = predict(model, x, names, "radar_network")
    original = json.loads((e09.HERE / "e09.json").read_text())["scores"]["radar_network"]
    for population in ("all", "active"):
        actual = summary(rows, values)[population]["brier"]
        if not np.isclose(actual, original[population]["municipal_peers_brier"], atol=1e-10, rtol=0):
            raise ValueError(f"Municipal baseline mismatch on {population}: {actual}")
    return rows, values


def main(cache):
    with np.load(cache / "47/panel.npz") as archive:
        network = Network(dict(archive))
    city = [network.sites.index(s) for s in e09.city_station_names()]
    officials = [network.sites.index(s) for s in CORE]
    calibration = donor_calibration(network, officials)
    rows, forecast = municipal_baseline(network, officials, city)
    result = {
        "panel_sha256": hashlib.sha256((cache / "47/panel.npz").read_bytes()).hexdigest(),
        "calibration": calibration,
        "municipal": evaluate(network, rows, forecast, city, calibration),
    }
    del rows, forecast
    fit_weights = json.loads((phase51.HERE / "fit.json").read_text())
    cases = phase51.load_cases(cache)
    original = json.loads((phase51.HERE / "scores.json").read_text())
    for name, subset, historical in (
        ("coast_all", cases["test"] + cases["city"], "confirmation"),
        ("coast_overlap", cases["city"], "city"),
    ):
        forecast = phase51.forecasts(subset, fit_weights)["unshrunk"]
        site = network.sites.index("coast")
        rows = np.array([[index(t // 60), site, h, y, a, 1] for t, h, y, a, *_ in subset])
        scores = evaluate(network, rows, forecast, city, calibration)
        actual = scores["arms"]["baseline"]["all"]["brier"]
        expected = original[historical]["all"]["brier"]["unshrunk"]
        if not np.isclose(actual, expected, atol=1e-10, rtol=0):
            raise ValueError(f"Coast baseline mismatch on {name}: {actual}")
        result[name] = scores
    output = HERE / "scores.json"
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    main(parser.parse_args().cache)
```
