"""Issue-time surface and forecast features at absolute IMS radar pixels."""

import sys
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "serving"), str(ROOT / "research/47-gauge-fusion")]
from geometry import EAST, IMAGE_SIZE, WEST, radar_cell
from sources import IDS, SITES, WINTER

LEADS = np.array([0, 15, 30, 60])
GAUGE = (
    "nearest",
    "distance",
    "age",
    "local",
    "upwind",
    "wet",
    "trend",
    "humidity",
    "humidity_trend",
    "wind_east",
    "wind_south",
    "coverage",
    "humidity_available",
    "wind_available",
)
METAR = ("humidity", "visibility", "wind", "rain", "age", "available")
GFS = (
    "rain",
    "humidity",
    "wind",
    "cape",
    "cloud",
    "offshore_rain",
    "hour_offset",
    "available",
)
NAMES = tuple(
    f"{group}_{name}"
    for group, fields in [("gauge", GAUGE), ("metar", METAR), ("gfs", GFS)]
    for name in fields
)


def _values(values, shape, ceilings):
    if not isinstance(values, np.ndarray) and any(
        isinstance(value, (bool, np.bool_))
        for value in np.asarray(values, dtype=object).flat
    ):
        raise ValueError("Boolean value in numeric observation")
    x = np.asarray(values)
    if (
        x.shape != shape
        or x.dtype.kind not in "fiu"
        or not np.isfinite(x).all()
        or (x < 0).any()
        or (x > ceilings).any()
    ):
        raise ValueError(f"Invalid weather observations, expected {shape}")
    return x.astype(float)


def _minute(stamp):
    dt = datetime.fromisoformat(stamp)
    if dt.utcoffset() is None or dt.second or dt.microsecond:
        raise ValueError(f"Expected timezone-aware minute: {stamp}")
    return int(dt.astimezone(UTC).timestamp()) // 60


@lru_cache(maxsize=65536)
def _ims_minute(stamp):
    if len(stamp) != 12 or not stamp.isdecimal():
        raise ValueError(f"Malformed IMS clock: {stamp}")
    dt = datetime.strptime(stamp, "%Y%m%d%H%M").replace(tzinfo=WINTER)
    return int(dt.timestamp()) // 60


def _airport(snapshot, issue):
    obs, stamp = snapshot["airport"], snapshot["airport_observed_utc"]
    if obs is None and stamp is None:
        return np.zeros(len(METAR))
    if obs is None or stamp is None:
        raise ValueError("Incomplete METAR packet")
    age = issue - _minute(stamp)
    obs = _values(obs, (4,), [100, np.inf, np.inf, 1])
    if not 20 <= age <= 120 or obs[3] not in (0, 1):
        raise ValueError("Invalid METAR time or rain flag")
    return np.r_[obs, age, 1.0]


def _gfs(snapshot, issue, pixels):
    forecasts = snapshot["gfs"]
    if forecasts is None:
        return np.zeros((len(pixels), 4, len(GFS)))
    data = _values(
        [forecasts[str(h)] for h in (15, 15, 30, 60)],
        (4, 10),
        [np.inf, 100, np.inf, np.inf, 100] * 2,
    )
    hours = (issue + np.maximum(LEADS, 15)) // 60
    if ((np.diff(hours) == 0) & np.any(data[1:] != data[:-1], axis=1)).any():
        raise ValueError("Conflicting GFS values for a single UTC hour")
    longitude = WEST + (pixels[:, 0] + 0.5) * ((EAST - WEST) / IMAGE_SIZE)
    weight = np.clip((longitude - 34.40) / (34.78 - 34.40), 0, 1)
    out = np.empty((len(pixels), 4, len(GFS)))
    offshore = data[:, 5:]
    out[..., :5] = offshore + weight[:, None, None] * (data[:, :5] - offshore)
    out[..., 5] = offshore[:, 0]
    # The archive's first forecast is the UTC hour containing +15, even for Now.
    out[..., 6] = hours * 60 - issue - LEADS
    out[..., 7] = 1
    return out


def _records(rows, issue, exclude, delay):
    stations = {site: {} for site in SITES if site != exclude}
    for row in rows:
        site = IDS[row["sid"]]
        if site == exclude:
            continue
        age = issue - _ims_minute(row["date_for_sort"])
        if not 30 <= age <= 265 or age % 5:
            raise ValueError(f"Invalid {site} station age {age}")
        if age >= 30 + delay:
            history = stations[site]
            if age in history:
                raise ValueError(f"Duplicate {site} station age {age}")
            history[age] = row
    return stations


def _site_history(site, history, snapshot, delay, *, age_limit=None):
    step = 5 if site == "kfar" else 10
    latest = min(history) if history else None
    limit = 30 + delay + step if age_limit is None else age_limit + 1
    if site == "coast":
        minute_mm = _values(snapshot["coast_mm"], (60,), np.inf)
        recent = minute_mm[30 - delay : 60 - delay]
        end_age = snapshot.get("coast_age", 20)
        if type(end_age) is not int or not 20 <= end_age <= 50:
            raise ValueError("Invalid age for complete Coast history")
        age, rate, mean = end_age + delay, recent[-5:].mean() * 60, recent.mean() * 60
    else:
        if latest is None or latest >= limit:
            return None
        periods = range(latest, latest + 30, step)
        if any(t not in history or history[t]["Rain"] == "-" for t in periods):
            return None
        mm = _values([history[t]["Rain"] for t in periods], (len(periods),), np.inf)
        age, rate, mean = latest, mm[0] * 60 / step, mm.sum() * 2
    humidity = change = east = south = has_rh = has_wind = 0.0
    if latest is not None and latest < limit:
        row = history[latest]
        if latest + 30 in history:
            rh = [row["RH"], history[latest + 30]["RH"]]
            if "-" not in rh:
                humidity, previous = _values(rh, (2,), 100)
                change, has_rh = humidity - previous, 1.0
        if site != "kfar" and "-" not in (row["WS"], row["WD"]):
            speed, direction = _values([row["WS"], row["WD"]], (2,), [np.inf, 360])
            radians = np.deg2rad(direction)
            east, south = -speed * np.sin(radians), speed * np.cos(radians)
            has_wind = 1.0
    return (
        *radar_cell(*SITES[site]),
        age,
        np.log1p(rate),
        np.log1p(mean),
        humidity,
        change,
        east,
        south,
        has_rh,
        has_wind,
    )


def _weights(distance2, age):
    # A four-pixel core avoids a singularity at a gauge and limits GPS jitter there.
    weight = np.exp(-age / 60) / (16 + distance2)
    return weight / weight.sum(axis=-1, keepdims=True)


def _gauges(snapshot, issue, pixels, motion, exclude, delay, age_limit=None):
    out = np.zeros((len(pixels), 4, len(GAUGE)))
    if exclude == "all":
        return out
    records = _records(snapshot["station_records"], issue, exclude, delay)
    sites = [
        _site_history(site, history, snapshot, delay, age_limit=age_limit)
        for site, history in records.items()
    ]
    usable = [site for site in sites if site is not None]
    if not usable:
        return out
    x, y, age, rate, mean, rh, change, east, south, has_rh, has_wind = np.asarray(
        usable
    ).T
    offsets = pixels[:, None, :] - np.stack([x, y], axis=-1)
    distance2 = np.square(offsets).sum(axis=-1)
    nearest = distance2.argmin(axis=-1)
    local = _weights(distance2, age)
    steps = (LEADS[:, None] + age) / 5
    projected = offsets[:, None] - motion[:, :, None] * steps[..., None]
    upwind = _weights(np.square(projected).sum(axis=-1), age)
    rh_weights = _weights(distance2[:, has_rh == 1], age[has_rh == 1])
    wind_weights = _weights(distance2[:, has_wind == 1], age[has_wind == 1])
    out[..., 0] = rate[nearest, None]
    out[..., 1] = np.sqrt(distance2.min(axis=-1))[:, None]
    out[..., 2] = age[nearest, None]
    out[..., 3] = (local @ rate)[:, None]
    out[..., 4] = upwind @ rate
    out[..., 5] = (local @ (rate > 0))[:, None]
    out[..., 6] = (local @ (rate - mean))[:, None]
    out[..., 7:9] = (rh_weights @ np.stack([rh, change], axis=-1)[has_rh == 1])[:, None]
    out[..., 9:11] = (wind_weights @ np.stack([east, south], axis=-1)[has_wind == 1])[
        :, None
    ]
    out[..., 11:] = (len(usable) / len(SITES), has_rh.any(), has_wind.any())
    return out


def extract(snapshot, pixels, motion, *, exclude=None, delay=0):
    """Compute [pixel, lead, feature] at Now, +15, +30, +60 from one verified snapshot."""
    if (
        exclude not in (None, "all", *SITES)
        or type(delay) is not int
        or not 0 <= delay <= 30
    ):
        raise ValueError("Invalid gauge exclusion or delay")
    pixels = np.asarray(pixels)
    if pixels.ndim != 2 or pixels.dtype.kind not in "iu":
        raise ValueError("Expected integer pairs of absolute IMS pixel coordinates")
    pixels = _values(pixels, (len(pixels), 2), IMAGE_SIZE - 1)
    motion = np.asarray(motion)
    if motion.dtype.kind not in "fiu":
        raise ValueError("Expected numeric motion vectors")
    if (
        not len(pixels)
        or motion.shape != (len(pixels), 4, 2)
        or not np.isfinite(motion).all()
    ):
        raise ValueError("Expected one finite motion vector per pixel and lead")
    issue = _minute(snapshot["issue_utc"])
    if issue % 5:
        raise ValueError("Expected a five-minute issue boundary")
    station = _gauges(snapshot, issue, pixels, motion, exclude, delay)
    airport = np.broadcast_to(_airport(snapshot, issue), (len(pixels), 4, len(METAR)))
    features = np.concatenate(
        [station, airport, _gfs(snapshot, issue, pixels)], axis=-1
    )
    if not np.isfinite(features).all():
        raise ValueError("Non-finite weather features")
    return features
