"""Resolve archived issue-time observations into portable, label-free Coast snapshots."""

import csv
import gzip
import json
import math
import re
import sys
from bisect import bisect_left, bisect_right
from datetime import UTC, datetime
from functools import cache
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

RESEARCH = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(RESEARCH / name) for name in ("51-coast-aux-replay", "49-coast-combinations")
]
import challenger
import live_client as lc
import replay
from auxiliary import bounded
from extra_reference import OFFSETS, projection, reference, scan_inventory, scan_stamp
from panel import index
from radar_panel import extract, initialize
from sources import NWP

LEADS = (15, 30, 60)


def minute(value):
    stamp = datetime.fromisoformat(value)
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=UTC)
    return int(stamp.timestamp()) // 60


def rain_amount(value):
    amount = float(value)
    if not math.isfinite(amount) or amount < 0:
        raise ValueError(f"Invalid gauge amount: {value}")
    return amount


def iso(t):
    return datetime.fromtimestamp(int(t) * 60, UTC).strftime("%Y-%m-%dT%H:%M:00Z")


def json_rows(path):
    with gzip.open(path, "rt") as f:
        return json.load(f)


def csv_rows(path):
    with gzip.open(path, "rt") if path.suffix == ".gz" else path.open() as f:
        return list(csv.DictReader(f))


def scan_issue(folder):
    t = datetime.strptime(folder.name, "%Y%m%d%H%M").replace(
        tzinfo=ZoneInfo("Asia/Jerusalem")
    )
    return int(t.timestamp()) // 60 + 10


def weather_vector(airport, infrared, sounding, gfs):
    def scaled(values, scales):
        return [bounded(v, s) for v, s in zip(values, scales, strict=True)]

    return {
        "metar": scaled(airport, (100, 10, 20, 1)),
        "infrared": infrared,
        "sounding": scaled(sounding, (100, 20)),
        "gfs": scaled(gfs, (5, 100, 40, 1000, 100) * 2),
    }


def fixed_regime(west, coast_mm, peers):
    votes = [west[1] > west[0], max(coast_mm[-15:]) > 0, (peers > 0).sum() >= 2]
    return bool(
        np.isfinite(west).all() and np.isfinite(peers).sum() >= 2 and sum(votes) < 2
    )


def radar_images(dataset, sites):
    initialize(sites)

    @cache
    def read(name):
        stats = extract((name, dataset.verified(name)))[1]
        if stats is None:
            raise ValueError(f"Unsupported radar image {name}")
        return stats

    return read


def upper_level(rows):
    near = [
        r
        for r in rows
        if r["pressure_hPa"].strip() and abs(float(r["pressure_hPa"]) - 850) <= 10
    ]
    if not near:
        return None
    r = min(near, key=lambda row: abs(float(row["pressure_hPa"]) - 850))
    cols = ("relative humidity_%", "wind speed_m/s")
    if any(not r[k].strip() for k in cols):
        return None
    return [float(r[k]) for k in cols]


class Archive:
    def __init__(self, coverage, raw, cache, station_cache, issues, folders):
        self.radar_by_stamp = {}
        self.folders = {scan_issue(f): f for f in folders}
        self.readings = replay.gauge_series(cache / "48/e10/coast-20261206-09.json")[2]
        for amount in self.readings.values():
            rain_amount(amount)
        needed = {scan_stamp(t - age) for t in issues for age in OFFSETS}
        self.images = scan_inventory([raw, station_cache / "scans", *folders], needed)
        initialize({"coast": lc.SITES["coast"]})

        self.ir = {}
        for f in [
            raw / ".radar-week/46-satellite/verified",
            coverage / "ir-extension",
            *(d / "infrared" for d in folders),
        ]:
            self.ir.update({int(p.stem) // 60: p for p in f.glob("*.png")})
        self.stations = {}
        for p in [
            *sorted((raw / ".radar-week/multisource46/ims-surface").glob("*.gz")),
            *sorted(station_cache.glob("surface-*.gz")),
            *sorted(station_cache.glob("kfar-*.gz")),
            *sorted((coverage / "extended-months").glob("surface-*.gz")),
            *sorted((coverage / "extended-months").glob("kfar-*.gz")),
        ]:
            for r in json_rows(p)["data"]["records"]:
                self.stations[lc.minute(r["date_for_sort"]), r["sid"]] = r
        self.station_keys = sorted(self.stations)
        self.air = {}
        air_dir = raw / "research/06-fusion/air/raw"
        for p in [
            *sorted(air_dir.glob("llbg*.csv")),
            *sorted((coverage / "extended-months").glob("airport-*.gz")),
            *sorted((coverage / "airport-raw").glob("*.gz")),
        ]:
            self.air.update(
                {minute(r["valid"]): r for r in csv_rows(p) if r["station"] == "LLBG"}
            )
        self.extended_reports = {
            minute(r["issue_utc"]): minute(r["airport_observed_utc"])
            for r in csv_rows(coverage / "extended-months/otherwise-complete.csv")
        }
        with np.load(cache / "47/panel.npz") as panel:
            self.panel_air = panel["airport"]
        self.sondes = {}
        for p in [
            *sorted(air_dir.glob("[0-9]" * 10 + ".csv")),
            *sorted((coverage / "soundings").glob("*.csv.gz")),
        ]:
            t = minute(datetime.strptime(p.name[:10], "%Y%m%d%H").isoformat())
            self.sondes[t] = upper_level(csv_rows(p))
        for d in folders:
            if (d / "sounding.json.gz").exists():
                obj = json_rows(d / "sounding.json.gz")
                self.sondes[minute(obj["requested_launch"])] = upper_level(
                    obj["profile"]
                )
        self.launches = sorted(self.sondes)
        self.gfs = {}
        for p in sorted(coverage.glob("gfs-*.json.gz")):
            hourly = [r["hourly"] for r in json_rows(p)]
            for i, stamp in enumerate(hourly[0]["time"]):
                self.gfs[minute(stamp)] = [
                    [h[k + "_previous_day1"][i] for k in NWP[:-1]] for h in hourly
                ]
        self.cloud = {
            minute(r["valid_utc"]): [
                float(r["on_low_cloud_pct"]),
                float(r["off_low_cloud_pct"]),
            ]
            for r in csv_rows(coverage / "noaa-low-cloud/coast-points.csv")
        }
        self.projections = {}
        with gzip.open(RESEARCH / "32-maximum/pairs.csv.gz", "rt") as f:
            for r in csv.DictReader(f):
                if r["scan_age_minutes"] == "10" and int(r["lead_minutes"]) in LEADS:
                    t = int(datetime.fromisoformat(r["issue_utc"]).timestamp()) // 60
                    if t in issues:
                        self.projections[t, int(r["lead_minutes"])] = [
                            float(r[k]) for k in ("growth", "live", "max5")
                        ]

    def airport(self, t, source):
        if source == "research_panel":
            values = self.panel_air[index(t - 20)]
            stamp = t - 20 - int(values[-1])
            visibility, rh, wind, rain = map(float, values[:4])
            row = self.air.get(stamp, {})
        else:
            if t in self.folders:
                rows = csv_rows(self.folders[t] / "airport.csv.gz")
                row = max(
                    (
                        r
                        for r in rows
                        if r["station"] == "LLBG"
                        and t - 120 <= minute(r["valid"]) <= t - 20
                    ),
                    key=lambda r: r["valid"],
                )
                stamp = minute(row["valid"])
            else:
                stamp = self.extended_reports[t]
                row = self.air[stamp]
            visibility, rh, wind = (float(row[k]) for k in ("vsby", "relh", "sknt"))
            code = row["wxcodes"]
            rain = (
                float("RA" in code or "DZ" in code) if code not in ("", "M") else np.nan
            )
        if not np.isfinite(rain):
            obs = re.split(
                r"\b(?:TEMPO|BECMG|NOSIG|RMK|PROB30|PROB40|FM[0-9]{4,6})\b",
                row.get("metar", ""),
            )[0].split()
            if "LLBG" in obs and "CAVOK" in obs:
                rain = 0.0
        if not (
            20 <= t - stamp <= 120 and np.isfinite([rh, visibility, wind, rain]).all()
        ):
            raise ValueError(f"Incomplete airport observation at {iso(t)}")
        return stamp, [rh, visibility, wind, rain]

    def sounding(self, t):
        pos = bisect_right(self.launches, t - 210) - 1
        if pos >= 0:
            stamp = self.launches[pos]
            if t - stamp <= 1320 and self.sondes[stamp] is not None:
                return stamp, self.sondes[stamp]
        raise ValueError(f"Incomplete sounding at {iso(t)}")

    def radar(self, stamp):
        if stamp in self.radar_by_stamp:
            return self.radar_by_stamp[stamp]
        stats = extract((stamp, self.images[stamp]))[1]
        if stats is None:
            raise ValueError(f"Unsupported scan {stamp}")
        self.radar_by_stamp[stamp] = stats[0]
        return stats[0]

    def snapshot(self, t, source, image_ref):
        first = t - t % 10 - 260
        if t in self.folders:
            rows = json_rows(self.folders[t] / "stations.json.gz")
        else:
            lo, hi = (
                bisect_left(self.station_keys, (first, "")),
                bisect_left(self.station_keys, (t - 29, "")),
            )
            rows = [self.stations[k] for k in self.station_keys[lo:hi]]
        data = lc.observation_panel(t, first, rows, self.readings)
        stamps = [scan_stamp(t - age) for age in OFFSETS]
        paths = [self.images[k] for k in stamps]
        if all((t, h) in self.projections for h in LEADS):
            projected = np.array([self.projections[t, h] for h in LEADS])
        else:
            projected = projection((t, paths))[1]
            if projected is None:
                raise ValueError(f"Missing projection at {iso(t)}")
        for age in (20, 10):
            data["radar"][(t - age - first) // 5, 0] = self.radar(scan_stamp(t - age))
        net = replay.Network(data, first)
        i = (t - first) // 5
        surface_index = i - 6 - (i - 6) % 2
        wx = data["surface"][surface_index]
        if not (
            np.isfinite(net.history[i - 6]).all()
            and np.isfinite(wx[:, 0]).all()
            and np.isfinite(wx[[0, 2, 3, 4], 1:3]).all()
            and np.isfinite(wx[1, 4])
            and np.isfinite(wx[2, 3])
            and np.isfinite(data["surface"][surface_index - 12, 2, 3])
        ):
            raise ValueError(f"Incomplete station histories at {iso(t)}")
        at, airport = self.airport(t, source)
        launch, upper = self.sounding(t)
        ir_stamp = (t - 30) // 30 * 30
        ir_paths = [self.ir[s] for s in (ir_stamp - 30, ir_stamp)]
        ir_values = [image_ref(p, brightness=True)[1] for p in ir_paths]
        ir = [ir_values[1], ir_values[1] - ir_values[0]]
        numerics, vectors = {}, {}
        for h in LEADS:
            target = (t + h) // 60 * 60
            gfs = [
                v
                for group, cloud in zip(
                    self.gfs[target], self.cloud[target], strict=True
                )
                for v in [*group, cloud]
            ]
            if not np.isfinite(gfs).all():
                raise ValueError(f"Incomplete GFS at {iso(t)}")
            numerics[str(h)] = gfs
            vectors[str(h)] = weather_vector(airport, ir, upper, gfs)
        snapshot = {
            "issue_utc": iso(t),
            "radar": [image_ref(p)[0] for p in paths],
            "radar_projection": projected.tolist(),
            "radar_observed_utc": [iso(t - age) for age in OFFSETS],
            "infrared_observed_utc": [iso(ir_stamp - 30), iso(ir_stamp)],
            "station_records": [
                r for r in rows if first <= lc.minute(r["date_for_sort"]) <= t - 30
            ],
            "coast_mm": [self.readings[m] for m in range(t - 79, t - 19)],
            "coast_network_minutes": {
                iso(m): self.readings[m]
                for m in range(first - 4, t - 29)
                if m in self.readings
            },
            "network_gauge_rates": dict(
                zip(net.sites, net.history[i - 6].tolist(), strict=True)
            ),
            "airport_observed_utc": iso(at),
            "airport": airport,
            "sounding_launch_utc": iso(launch),
            "sounding": upper,
            "infrared": [image_ref(p)[0] for p in ir_paths],
            "infrared_brightness_trend": ir,
            "gfs": numerics,
        }
        return snapshot, net, i, projected, vectors


def incumbent(t, net, i, projected, vectors, readings, models):
    blend, anchor, fit = models
    baseline, gate = {}, {}
    for h in LEADS:
        packet = next(replay.packets(net, np.array([i]), h))
        ref, active, _ = reference(h, [t], {t: projected}, readings)
        gate[str(h)] = bool(active[0])
        baseline[str(h)] = replay.coast_blend.predict(
            blend,
            anchor,
            h,
            float(1 - ref[0, 0]),
            gate[str(h)],
            packet["features"],
            packet["subsets"],
        )["wet_probability"]
    packet = {
        "champion": {"model": challenger.auxiliary.CHAMPION, "probability": baseline},
        "features": vectors,
    }
    return challenger.forecast(packet, gate, fit, full_strength=True)
