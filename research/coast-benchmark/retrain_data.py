"""Prepare issue-time predictors and train-key-only auxiliary targets for Coast refitting."""

import csv
import gzip
from functools import cache

import numpy as np
from score import LEADS, Benchmark
from sensor_archive import (
    RESEARCH,
    csv_rows,
    extract,
    fixed_regime,
    initialize,
    json_rows,
    lc,
    minute,
    rain_amount,
    replay,
    weather_vector,
)


def panel(directory, split):
    dataset = Benchmark(directory)
    training = split == "train"
    columns = csv_rows(dataset.verified(split + ".csv.gz"))
    issues = sorted({(r["issue_utc"], r["snapshot"]) for r in columns})
    keys = [(stamp, h) for stamp, _ in issues for h in LEADS]
    if keys != [(r["issue_utc"], int(r["lead_min"])) for r in columns]:
        raise ValueError("Expected one ordered row per forecast and lead")
    y = np.array([int(r["rain"]) for r in columns]) if training else None
    initialize(lc.SITES)

    @cache
    def radar(name):
        v = extract((name, dataset.verified(name)))[1]
        if v is None:
            raise ValueError(f"Unsupported training or inference scan {name}")
        return v

    timestamps = np.array([minute(stamp) for stamp, h in keys])
    leads = np.tile(LEADS, len(issues))
    target = timestamps + leads
    stations, future_scans = {}, {}
    rows = []
    for stamp, name in issues:
        snapshot = json_rows(dataset.verified(name))
        if snapshot["issue_utc"] != stamp:
            raise ValueError(name)
        if training:
            for r in snapshot["station_records"]:
                if r.get("Rain") not in (None, "-", ""):
                    k = lc.minute(r["date_for_sort"]), lc.IDS[r["sid"]]
                    value = rain_amount(r["Rain"])
                    if k in stations and stations[k] != value:
                        raise ValueError(f"Conflicting gauge observations {k}")
                    stations[k] = value
            for time, image in zip(
                snapshot["radar_observed_utc"], snapshot["radar"], strict=True
            ):
                k = minute(time)
                if k in future_scans and future_scans[k] != image:
                    raise ValueError(f"Conflicting scans at {time}")
                future_scans[k] = image
        rows.append(snapshot)

    sites = list(lc.SITES)
    station_y = np.full((len(keys), len(sites)), np.nan)
    echo_y = np.full_like(station_y, np.nan)
    peak = None
    if training:
        window = {int(t + k) for t in target for k in range(-4, 6)}
        with gzip.open(RESEARCH / "32-maximum/gauge.csv.gz", "rt") as f:
            readings = {
                t: rain_amount(r["mm"])
                for r in csv.DictReader(f)
                if (t := minute(r["target"])) in window
            }
        peak = np.digitize(
            [max(readings[int(t) + k] for k in range(-4, 6)) for t in target],
            [0.1, 0.2, 0.3, 0.7],
        )
        np.testing.assert_array_equal(peak > 0, y)
        station_y[:, 0] = y
        for j, t in enumerate(target):
            for site, step in zip(sites[1:], (5, 10, 10, 10), strict=True):
                values = [
                    stations.get((int(t + 5 - k), site)) for k in range(0, 10, step)
                ]
                if None not in values:
                    station_y[j, sites.index(site)] = max(values) > 0
            if t in future_scans and t + 5 in future_scans:
                echo_y[j] = (
                    np.maximum(
                        radar(future_scans[t])[:, 1], radar(future_scans[t + 5])[:, 1]
                    )
                    >= 0.1
                )

    views = {}
    ref_x, active, route, aux = [], [], [], []
    for j, snap in enumerate(rows):
        t = timestamps[j * 3]
        first = t - t % 10 - 260
        i = (t - first) // 5
        readings = {minute(k): v for k, v in snap["coast_network_minutes"].items()}
        data = lc.observation_panel(t, first, snap["station_records"], readings)
        for age, pos in ((20, 1), (10, 3)):
            data["radar"][i - age // 5] = radar(snap["radar"][pos])
        net = replay.Network(data, first)
        wet_minutes = dict(zip(range(t - 79, t - 19), snap["coast_mm"], strict=True))
        gauge = replay.gauge_features(wet_minutes, t)
        peers = net.history[i - 6, 1:, 1]
        west = data["radar"][[i - 4, i - 2], 0, 3]
        choose_fixed = fixed_regime(west, snap["coast_mm"], peers)
        for k, h in enumerate(LEADS):
            projection = snap["radar_projection"][k]
            ref_x.append([*projection, *gauge])
            active.append(max(projection) > 0 or gauge[1] > 0 or gauge[3] > 0)
            route.append(choose_fixed)
            aux.append(
                weather_vector(
                    snap["airport"],
                    snap["infrared_brightness_trend"],
                    snap["sounding"],
                    snap["gfs"][str(h)],
                )
            )
        for site in range(len(sites) if training else 1):
            # The masking draw is shared across leads, at the same rate as the original experiment.
            rng = np.random.default_rng([4700 + site, int(t)])
            draw = rng.random()
            hidden = (
                [site]
                if draw < 0.35
                else list(np.flatnonzero(rng.random(len(sites)) <= 0.35))
                if draw < 0.55
                else []
            )
            specs = {"full": (), "hidden": (0,), "donor": (0, 2, 3, 4)}
            if training:
                specs.update(mixed=tuple(hidden), strict_mixed=tuple({0, *hidden}))
            for view, blocked in specs.items():
                if (view == "donor" and site != 0) or (
                    view == "strict_mixed" and site == 0
                ):
                    continue
                v, fields, *_ = net.features(np.array([i]), site, 15, blocked=blocked)
                if view not in views:
                    views[view] = np.full(
                        (len(keys), len(sites) if training else 1, len(fields)),
                        np.nan,
                        dtype=np.float32,
                    )
                ix = slice(j * 3, j * 3 + 3)
                views[view][ix, site] = v[0]
                views[view][ix, site, 0] = LEADS
    return {
        "keys": keys,
        "t": timestamps,
        "h": leads,
        "months": np.array([stamp[:7] for stamp, h in keys]),
        "active": np.array(active),
        "route": np.array(route),
        "x": np.array(ref_x),
        "aux": aux,
        "views": views,
        "fields": fields,
        "peak": peak,
        "y": y,
        "station_y": station_y,
        "echo_y": echo_y,
    }


def add_training_targets(p, archive):
    """Recover donor and echo supervision only for the existing train verification times."""
    import panel as original

    if p["y"] is None:
        raise ValueError("Auxiliary labels belong only to training")
    target = p["t"] + p["h"]
    with np.load(archive) as data:
        sites = [list(data["names"]).index(n) for n in lc.SITES]
        rain = data["rain"][:, sites]
        echo = data["radar"][:, sites, 1]
        steps = data["steps"][sites]
    for row, t in enumerate(target):
        i = original.index(t)
        if i < 1 or i + 1 >= len(echo):
            continue
        if original.CLOCK[i] != t:
            raise ValueError("Off-grid verification timestamp")
        for site, step in enumerate(steps):
            pair = echo[i : i + 2, site]
            if np.isfinite(pair).all():
                value = pair.max() >= 0.1
                if (
                    np.isfinite(p["echo_y"][row, site])
                    and p["echo_y"][row, site] != value
                ):
                    raise ValueError("Conflicting radar target")
                p["echo_y"][row, site] = value
            if site:
                amounts = [rain[i + 1 - k // 5, site] for k in range(0, 10, int(step))]
                if np.isfinite(amounts).all():
                    value = max(amounts) > 0
                    if (
                        np.isfinite(p["station_y"][row, site])
                        and p["station_y"][row, site] != value
                    ):
                        raise ValueError("Conflicting station target")
                    p["station_y"][row, site] = value
