"""Archived environmental predictors as available by radar scan time."""
import csv
import json
import math
import sys
from bisect import bisect_right
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from zoneinfo import ZoneInfo

BASE = Path(__file__).resolve().parents[1] / "06-fusion"
sys.path.insert(0, str(BASE / "air"))
from signals import num, uv

EXTRA = Path(__file__).resolve().parent / "cache/weather"
LOCAL = ZoneInfo("Asia/Jerusalem")
UTC = timezone.utc
WINTER = timezone(timedelta(hours=2))
MISSING = float("nan")

GROUPS = {
    "surface": ("coast_rain30", "inland_rain30", "coast_rain_change30",
                "coast_rh", "pressure_trend60", "coast_wind_u", "coast_wind_v"),
    "airport": ("metar_wet", "metar_low_ceiling", "metar_rh", "metar_u",
                "metar_v", "metar_pressure_change3h", "metar_thunder"),
    "balloon": ("sonde_rh850", "sonde_u850", "sonde_v850", "sonde_shear"),
    "gfs": ("gfs_land_rain", "gfs_sea_rain", "gfs_land_rh", "gfs_sea_rh", "gfs_land_cloud",
            "gfs_sea_cloud", "gfs_pressure_gradient", "gfs_sea_cape", "gfs_land_wind_u"),
    "satellite": ("ir_local", "ir_west", "ir_trend", "ir_texture", "wv_local"),
    "lightning": ("lightning_fraction", "lightning_region_fraction"),
    "satellite_precipitation_colour": ("hsaf_local", "hsaf_offshore", "rgb_blue_contrast"),
}
COLUMNS = tuple(name for group in GROUPS.values() for name in group)


def utc_scan(scan):
    local = datetime.strptime(scan, "%Y%m%d%H%M") if isinstance(scan, str) else scan
    if local.tzinfo is None:
        first = local.replace(tzinfo=LOCAL, fold=0)
        second = local.replace(tzinfo=LOCAL, fold=1)
        if first.utcoffset() != second.utcoffset():
            raise ValueError(f"Unresolved local clock change at {local}; pass a UTC timestamp")
        local = first
    return local.astimezone(UTC)


def recent_time(times, stamp, lag, expiry):
    i = bisect_right(times, stamp - timedelta(minutes=lag)) - 1
    if i >= 0 and stamp - times[i] <= timedelta(minutes=expiry):
        return times[i]
    return None


@lru_cache(maxsize=1)
def ground_rows():
    rows = json.loads((BASE / "surface/cache/observations.json").read_text())
    for path in sorted(EXTRA.glob("*-station.json")):
        for record in json.loads(path.read_text())["data"]["records"]:
            key = record["sid"]+"/"+record["date_for_sort"]
            rows[key] = {k: record[k] for k in ("Rain","WS","WD","RH","BP") if k in record}
    return rows


def surface(stamp):
    end = stamp.astimezone(WINTER) - timedelta(minutes=30)
    end = end.replace(minute=end.minute // 10 * 10, second=0, microsecond=0)

    def value(station, key, age):
        time = (end - timedelta(minutes=age)).strftime("%Y%m%d%H%M")
        value = ground_rows().get(f"{station}/{time}", {}).get(key)
        return MISSING if value in (None, "", "-") else float(value)

    def rain(station, age):
        return sum(value(station, "Rain", age + shift) for shift in (0, 10, 20))

    coast = rain(178, 0)
    wind = value(178, "WS", 0)
    bearing = math.radians(value(178, "WD", 0))
    return dict(coast_rain30=coast, inland_rain30=rain(54, 0), coast_rain_change30=coast-rain(178, 30),
                coast_rh=value(178, "RH", 0), pressure_trend60=value(54, "BP", 0)-value(54, "BP", 60),
                coast_wind_u=-wind*math.sin(bearing), coast_wind_v=-wind*math.cos(bearing))


def profiles_from(paths):
    rows = {}
    for path in paths:
        levels = {}
        with path.open() as f:
            for row in csv.DictReader(f):
                if not all(row[k].strip() for k in ("pressure_hPa","wind direction_degree","wind speed_m/s")):
                    continue
                pressure = float(row["pressure_hPa"])
                level = min((925,850,700),key=lambda nominal: abs(pressure-nominal))
                distance = abs(pressure-level)
                if distance>10 or level in levels and levels[level][0]<=distance:
                    continue
                heading, speed = float(row["wind direction_degree"]), float(row["wind speed_m/s"])
                moisture = row["relative humidity_%"].strip()
                rh = float(moisture) if moisture else MISSING
                u,v = uv(heading,speed)
                valid = 0<=heading<=360 and 0<=speed<=100
                levels[level] = (distance,u,v,rh if 0<=rh<=100 else MISSING,valid)
        if 850 in levels and levels[850][4]:
            _,u,v,rh,_=levels[850]
            shear = MISSING
            if all(level in levels and levels[level][4] for level in (925,700)):
                shear = math.hypot(levels[925][1]-levels[700][1],levels[925][2]-levels[700][2])
            t = datetime.strptime(path.stem,"%Y%m%d%H").replace(tzinfo=UTC)
            rows[t] = dict(sonde_u850=u,sonde_v850=v,sonde_rh850=rh,sonde_shear=shear)
    return rows


@lru_cache(maxsize=1)
def air_rows():
    metars = {}
    for path in [*sorted((BASE/"air/raw").glob("llbg*.csv")), *sorted(EXTRA.glob("*-airport.csv"))]:
        with path.open() as f:
            for record in csv.DictReader(f):
                t = datetime.strptime(record["valid"], "%Y-%m-%d %H:%M").replace(tzinfo=UTC)
                speed, heading = num(record["sknt"]), num(record["drct"])
                u, v = uv(heading, None if speed is None else speed*.5144444)
                pressure = num(record["alti"])
                heights = [num(record[f"skyl{i}"]) for i in range(1,5)
                           if record[f"skyc{i}"] in ("BKN","OVC","VV") and num(record[f"skyl{i}"]) is not None]
                low = float(min(heights)<=3000) if heights else (0.0 if "CAVOK" in record["metar"] or record["skyc1"]!="M" else None)
                codes = record["wxcodes"]
                metars[t] = dict(metar_u=u, metar_v=v, metar_wet=int(any(w in codes for w in ("RA","DZ","SN","GR","GS"))),
                                 metar_rh=num(record["relh"]), metar_pressure_hpa=None if pressure is None else pressure*33.8639,
                                 metar_low_ceiling=low, metar_thunder=int("TS" in codes))
    profiles = profiles_from([*sorted((BASE/"air/raw").glob("[0-9]"*10+".csv")),
                              *sorted((EXTRA/"balloon").glob("[0-9]"*10+".csv"))])
    return metars, sorted(metars), profiles, sorted(profiles)


def air(stamp):
    metars, mt, profiles, pt = air_rows()
    at = recent_time(mt, stamp, 20, 120)
    st = recent_time(pt, stamp, 210, 1320)
    row = {}
    if at is not None:
        row.update(metars[at])
        old = recent_time(mt, at-timedelta(hours=3), 0, 60)
        if old and metars[old]["metar_pressure_hpa"] is not None and row["metar_pressure_hpa"] is not None:
            row["metar_pressure_change3h"] = row["metar_pressure_hpa"]-metars[old]["metar_pressure_hpa"]
    if st is not None:
        row.update(profiles[st])
    return row


@lru_cache(maxsize=1)
def gfs_rows():
    rows = {}
    for path in [*sorted((BASE/"nwp").glob("????-??-??-*.json")),
                 *sorted(EXTRA.glob("*-land.json")), *sorted(EXTRA.glob("*-sea.json"))]:
        site = path.stem.rsplit("-", 1)[1]
        data = json.loads(path.read_text())
        if data["utc_offset_seconds"] != 0:
            raise ValueError(f"Expected UTC archive in {path.name}")
        hourly = data["hourly"]
        for i, key in enumerate(hourly["time"]):
            t = datetime.fromisoformat(key).replace(tzinfo=UTC)
            rows.setdefault(t, {})[site] = {k.removesuffix("_previous_day1"): (MISSING if v[i] is None else v[i])
                                               for k, v in hourly.items() if k.endswith("_previous_day1")}
    return rows


def gfs(stamp):
    row = gfs_rows().get(stamp.replace(minute=0, second=0, microsecond=0))
    if row is None:
        return {}
    land, sea = row["land"], row["sea"]
    return dict(gfs_land_rain=land["precipitation"], gfs_sea_rain=sea["precipitation"],
                gfs_land_rh=land["relative_humidity_2m"], gfs_sea_rh=sea["relative_humidity_2m"],
                gfs_land_cloud=land["cloud_cover_low"], gfs_sea_cloud=sea["cloud_cover_low"],
                gfs_pressure_gradient=sea["pressure_msl"]-land["pressure_msl"], gfs_sea_cape=sea["cape"],
                gfs_land_wind_u=-land["wind_speed_10m"]*math.sin(math.radians(land["wind_direction_10m"])))


@lru_cache(maxsize=1)
def satellite_rows():
    series = {k: {} for k in GROUPS["satellite"]+GROUPS["lightning"]+GROUPS["satellite_precipitation_colour"]}
    paths = [BASE/"satellite/features.csv", BASE/"satellite/season.csv"]
    if (EXTRA/"imagery.csv").exists():
        paths.append(EXTRA/"imagery.csv")
    paths += sorted(EXTRA.glob("cloud-rain-*.csv"))
    for path in paths:
        with path.open() as f:
            for row in csv.DictReader(f):
                # The image exporter used fold=0 for its archive filenames.
                date = datetime.strptime(row["stamp"], "%Y%m%d%H%M").replace(tzinfo=LOCAL, fold=0).astimezone(UTC)
                for key, values in series.items():
                    if row.get(key):
                        values[date] = float(row[key])
    return {key: (values, sorted(values)) for key, values in series.items()}


def satellite(stamp):
    out = {}
    for key, (values, times) in satellite_rows().items():
        # Image timestamps precede their feature row by 30 min (45 for water vapour).
        # A second 30-minute allowance caps staleness without using the next feature row.
        latest = recent_time(times, stamp, 0, 30)
        if latest is not None:
            out[key] = values[latest]
    return out


@lru_cache(maxsize=100000)
def _features(stamp):
    raw = surface(stamp) | air(stamp) | gfs(stamp) | satellite(stamp)
    return tuple(float(raw[k]) if k in raw and raw[k] is not None else MISSING for k in COLUMNS)


def weather_features(scan):
    """Return finite native-unit observations or NaN when the corresponding feed is unavailable."""
    return dict(zip(COLUMNS, _features(utc_scan(scan))))
