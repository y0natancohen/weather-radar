"""Construct five-minute UTC grids with native-interval rain labels and separate source clocks."""

import csv
import gzip
import itertools
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from radar_panel import station_coords
from sources import CACHE, IDS, MONTHS, NWP, ROOT, WINTER

sys.path.insert(0, str(ROOT / "research/46-multisource"))
import satellite

sys.path.insert(0, str(ROOT / "research/06-fusion/air"))
import signals


def minute(s):
    if s.isdigit() and len(s) == 12:
        s = s[:8] + "T" + s[8:]
    return int(datetime.fromisoformat(s).replace(tzinfo=WINTER).timestamp()) // 60


START = minute("2024-12-31")
END = minute("2026-12-10")
CLOCK = np.arange(START, END, 5)
N = len(CLOCK)


def index(t):
    return (t - START) // 5


def blank(shape):
    return np.full(shape, np.nan, np.float32)


def lag(a, steps):
    """Look backward along the time axis without wrapping across the archive boundary."""
    if not steps:
        return a
    out = np.full_like(a, np.nan)
    out[steps:] = a[:-steps]
    return out


def aligned_sum(a, native, duration):
    if duration % native:
        raise ValueError("incompatible reporting interval")
    return sum(lag(a, i // 5) for i in range(0, duration, native))


def asof(records, cols):
    out = blank((N, len(cols) + 1))
    if not records:
        return out
    stamps = np.array(sorted(records))
    take = np.searchsorted(stamps, CLOCK, side="right") - 1
    valid = take >= 0
    vals = np.asarray([[records[t].get(k) for k in cols] for t in stamps], dtype=float)
    out[valid, :-1] = vals[take[valid]]
    out[valid, -1] = CLOCK[valid] - stamps[take[valid]]
    return out


def parse_ticks(path):
    values = blank(N * 5)
    with gzip.open(path, "rt") as f:
        for r in csv.DictReader(f):
            t = int(datetime.fromisoformat(r["target"]).timestamp()) // 60 - START
            if 0 <= t < len(values):
                values[t] = float(r["mm"])
    out = blank(N)
    # Five-minute bins end exactly on the grid timestamp.
    out[1:] = values[1:-4].reshape(-1, 5).sum(1)
    return out


def build(original):
    coords = station_coords()
    sites = list(coords)
    rain = blank((N, len(sites)))
    surface = blank((N, len(sites), 5))
    steps = np.full(len(sites), 10)
    cols = ["RH", "WS", "WD", "BP", "TD"]
    for year, month in MONTHS:
        tag = f"{year}-{month:02d}"
        files = [
            original / ".radar-week/multisource46/ims-surface" / (tag + ".json.gz"),
            CACHE / f"kfar-{tag}.gz",
        ]
        if not files[0].exists():
            files[0] = CACHE / f"surface-{tag}.gz"
        for path in files:
            with gzip.open(path) as stream:
                records = json.load(stream)["data"]["records"]
            for row in records:
                t = minute(row["date_for_sort"])
                j = sites.index(IDS[row["sid"]])
                if not START <= t < END:
                    continue
                if t % 5:
                    raise ValueError(row)
                for field in ["Rain", *cols]:
                    v = row.get(field)
                    if v is None or v in ("", "-"):
                        continue
                    v = float(v)
                    if not np.isfinite(v) or (field == "Rain" and not 0 <= v <= 200):
                        raise ValueError(row)
                    if field == "Rain":
                        rain[index(t), j] = v
                    else:
                        surface[index(t), j, cols.index(field)] = v
    coarse_coast = rain[:, sites.index("coast")].copy()
    with gzip.open(ROOT / "research/47-gauge-fusion/municipal.csv.gz", "rt") as stream:
        municipal = list(csv.DictReader(stream))
    for r in municipal:
        s = r["map_station_id"]
        if r["rain_mm_10min"] == "":
            continue
        t = int(datetime.fromisoformat(r["interval_end_local"]).timestamp()) // 60
        if s == "83":
            coarse_coast[index(t)] = float(r["rain_mm_10min"])
        elif s != "82":
            rain[index(t), sites.index(s)] = float(r["rain_mm_10min"])
    coast = sites.index("coast")
    rain[:, coast] = parse_ticks(ROOT / "research/32-maximum/gauge.csv.gz")
    steps[coast] = steps[sites.index("kfar")] = 5
    for s in ("IGIVAT1", "IHERZL11", "ITELAV7"):
        j = sites.index(s)
        steps[j] = 15
        for path in sorted(CACHE.glob(s + "-*.csv")):
            vals = np.loadtxt(path, delimiter=",", ndmin=2)
            for (t0, v0), (t1, v1) in itertools.pairwise(vals):
                if t1 - t0 == 15 and t1 % 5 == 4 and v1 >= v0:
                    rain[index(int(t1) + 1), j] = v1 - v0
    radar = np.load(CACHE / "radar.npz")
    np.testing.assert_array_equal(radar["names"], sites)
    rx = blank((N, len(sites), radar["x"].shape[2]))
    ix = index(radar["t"])
    inside = (ix >= 0) & (ix < N)
    rx[ix[inside]] = radar["x"][inside]
    met = {}
    for f in [
        *sorted((original / "research/06-fusion/air/raw").glob("llbg*.csv")),
        *sorted(CACHE.glob("airport-*.gz")),
    ]:
        with gzip.open(f, "rt") if f.suffix == ".gz" else f.open() as stream:
            for r in csv.DictReader(stream):
                t = (
                    int(
                        datetime.fromisoformat(r["valid"])
                        .replace(tzinfo=UTC)
                        .timestamp()
                    )
                    // 60
                )
                # M in the decoded weather column can mean absent weather or missing information.
                met[t] = {
                    k: float(r[k])
                    for k in ("vsby", "relh", "sknt")
                    if r[k] not in ("M", "")
                }
                if r["wxcodes"] not in ("M", ""):
                    met[t]["rain"] = int("RA" in r["wxcodes"] or "DZ" in r["wxcodes"])
    airport = asof(met, ["vsby", "relh", "sknt", "rain"])
    signals.HERE = original / "research/06-fusion/air"
    upper = asof(
        {int(t.timestamp()) // 60: v for t, v in signals.read_profiles().items()},
        ["sonde_u850", "sonde_v850", "sonde_rh850", "sonde_shear"],
    )
    gfs = blank((N, 2 * len(NWP)))
    for p in sorted(CACHE.glob("gfs-*.gz")):
        with gzip.open(p) as stream:
            places = json.load(stream)
        for place, record in enumerate(places):
            h = record["hourly"]
            for i, ts in enumerate(h["time"]):
                t = (
                    int(datetime.fromisoformat(ts).replace(tzinfo=UTC).timestamp())
                    // 60
                )
                if START <= t < END:
                    gfs[
                        index(t) : index(t) + 12,
                        place * len(NWP) : (place + 1) * len(NWP),
                    ] = [h[c + "_previous_day1"][i] for c in NWP]
    satellite.CACHE = original / ".radar-week/46-satellite/verified"
    ir = blank((N, len(sites), 2))
    xy = np.array(list(coords.values()))
    for t, path in satellite.paths().items():
        i = index(t // 60)
        if i < 6 or i >= N or t % 1800:
            continue
        temp, _ = satellite.sample(satellite.image(path), xy[:, 1], xy[:, 0])
        ir[i : i + 6, :, 0] = temp
        ir[i : i + 6, :, 1] = temp - ir[i - 6, :, 0]
    np.savez_compressed(
        CACHE / "panel.npz",
        names=sites,
        xy=xy,
        steps=steps,
        rain=rain,
        coarse_coast=coarse_coast,
        radar=rx,
        surface=surface,
        ir=ir,
        gfs=gfs,
        airport=airport,
        upper=upper,
    )
    print("Panel built", len(sites), "stations", flush=True)


if __name__ == "__main__":
    build(Path(sys.argv[1]).resolve())
