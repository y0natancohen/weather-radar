"""Causal IMS donor rain and surface channels on the phase 46 issue clock."""
from datetime import datetime, timedelta, timezone
from functools import lru_cache
import gzip
import json
import os
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / ".radar-week/multisource46/ims-surface"
WINTER = timezone(timedelta(hours=2))
DONORS = {
    "bet_dagan": ("54", 32.0070, 34.8140),
    "ashdod": ("124", 31.8342, 34.6374),
    "hadera": ("46", 32.4730, 34.8820),
}
NAMES = {"178":"Tel Aviv Coast", "54":"Bet Dagan", "124":"Ashdod Port", "46":"Hadera Port"}
TARGET = 32.0580, 34.7588
CHANNELS = {"Rain": (0, 200), "WS": (0, 150), "WD": (0, 360),
            "RH": (0, 100), "BP": (800, 1100)}


def month_packet(year, month):
    start = datetime(year, month, 1, tzinfo=WINTER)
    end = (start + timedelta(days=32)).replace(day=1)
    key = start.strftime("%Y%m%d%H%M") + "/" + end.strftime("%Y%m%d%H%M")
    path = CACHE / f"{year:04d}-{month:02d}.json.gz"
    if not path.exists():
        url = ("https://ims.gov.il/en/envista_station_all_data_time_range/"
               "178&54&124&46/Rain&WS&WD&RH&BP/" + key + "/1/W/C/M/W")
        proc = subprocess.run(["curl","--fail","--silent","--show-error","--location",
                               "--compressed","--connect-timeout","10","--max-time","60",
                               "--retry","2",url], check=True, capture_output=True)
        records = json.loads(proc.stdout)["data"]["records"]
        if not isinstance(records, list):
            raise ValueError(f"Malformed IMS station response for {key}")
        CACHE.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=CACHE, delete=False) as tmp:
            tmp.write(gzip.compress(proc.stdout, mtime=0))
        os.replace(tmp.name, path)
    with gzip.open(path) as stream:
        return json.load(stream)["data"]["records"]


@lru_cache(maxsize=1)
def archive(months):
    lo = int(datetime(*months[0], 1, tzinfo=WINTER).timestamp())//600
    hi = (datetime(*months[-1], 1, tzinfo=WINTER) + timedelta(days=32)).replace(day=1)
    size = int(hi.timestamp())//600-lo+1
    arrays = {(sid, ch):np.full(size, np.nan) for sid in NAMES for ch in CHANNELS}
    for year, month in months:
        for row in month_packet(year, month):
            sid = row["sid"]
            if row["sname"] != NAMES[sid]:
                raise ValueError(f"Wrong station for {sid}")
            stamp = row["date_for_sort"]
            t = datetime.fromisoformat(stamp[:8]+"T"+stamp[8:]).replace(tzinfo=WINTER)
            idx = int(t.timestamp())//600 - lo
            if not 0 <= idx < size or t.minute%10:
                raise ValueError(f"Invalid observation clock: {stamp}")
            for ch, (lower, upper) in CHANNELS.items():
                raw = row.get(ch)
                if raw in (None, "", "-"):
                    continue
                value = float(raw)
                if not lower <= value <= upper:
                    raise ValueError(f"Invalid {sid}/{ch}: {value}")
                arr = arrays[sid, ch]
                if np.isfinite(arr[idx]) and value != arr[idx]:
                    raise ValueError(f"Conflicting observation {sid}/{ch}/{stamp}")
                arr[idx] = value
    return lo, arrays


def transport(east, north, disp, age, readings, lead):
    """Weight measured donor rain by travel time and cross-track distance."""
    speed = np.hypot(east, north)
    denom = np.maximum(speed, 1)
    along = (east*disp[0]+north*disp[1])/denom
    cross = np.abs(east*disp[1]-north*disp[0])/denom
    minutes = along / (.06*denom)
    valid = np.isfinite(speed) & np.isfinite(readings).all(axis=1)
    # Each donor reading sums ten minutes. Its midpoint precedes its timestamp.
    arrival = minutes[:, None] - (age[:, None]+5+np.arange(readings.shape[1])*10)
    weight = np.exp(-.5*((arrival-lead)/15)**2 - .5*(cross[:, None]/4)**2)
    evidence = np.sum(readings * weight, axis=1)
    eligible = (speed>=1) & (along>0) & (minutes<=180)
    return np.where(valid, np.where(eligible, evidence, 0.), np.nan)


def features(issue, *, lead_minutes, vx, vy, lag_minutes=30):
    """vx and vy are issue-time radar storm velocities in m/s east and north."""
    times = np.asarray(issue, dtype=np.int64)
    if times.ndim != 1 or not times.size or np.any(times%60) or lag_minutes < 0:
        raise ValueError("Expected aligned issue epochs and nonnegative publication lag")
    cutoff = (times-lag_minutes*60)//600
    blocks = np.unique(np.concatenate([cutoff-k for k in range(12)]))
    months = set()
    for day in np.unique((blocks*600+7200)//86400):
        d = datetime.fromtimestamp(int(day)*86400, timezone.utc)
        months.add((d.year,d.month))
    lo, rows = archive(tuple(sorted(months)))
    idx = cutoff-lo
    age = (times-cutoff*600)/60
    ws, wd = rows["178","WS"][idx], np.deg2rad(rows["178","WD"][idx])
    east, north = -ws*np.sin(wd), -ws*np.cos(wd)
    out = {"humidity_coast":rows["178","RH"][idx],
           "pressure_dagan_change60":rows["54","BP"][idx] - rows["54","BP"][idx-6],
           "wind_east_ms":east,"wind_north_ms":north}
    radar_east = np.broadcast_to(np.asarray(vx, dtype=float), times.shape)
    radar_north = np.broadcast_to(np.asarray(vy, dtype=float), times.shape)
    available = np.zeros(times.size, dtype=bool)
    for name, (sid, lat, lon) in DONORS.items():
        readings = rows[sid,"Rain"][idx[:,None]-np.arange(12)]
        for n in (3,12):
            out[f"donor_{name}_rain{10*n}"] = np.sum(readings[:,:n], axis=1)
        available |= np.isfinite(readings).all(axis=1)
        dx = (TARGET[1]-lon)*111.195*np.cos(np.deg2rad((TARGET[0]+lat)/2))
        dy = (TARGET[0]-lat)*111.195
        for prefix, u, v in (("windgeom",east,north),("radargeom",radar_east,radar_north)):
            out[f"{prefix}_{name}_arrival"] = transport(u,v,(dx,dy),age,readings,lead_minutes)
    out.update(avail_donor=available, avail_wind=available & np.isfinite(east+north),
               avail_radargeom=available & np.isfinite(radar_east+radar_north),
               avail_humidity=np.isfinite(out["humidity_coast"]),
               avail_pressure=np.isfinite(out["pressure_dagan_change60"]))
    return out
