"""IMS station-local rain labels for the February and November–December calendars.

Run python research/44-spatial/sites.py to cache public data and inspect coverage.
The IMS meteorological database site uses https://ims.gov.il/en/envista_station_info
for channel IDs. Coordinates use IMS station sheets, including station_data/165
(Qarne Shomeron), /184 (Bet Dagan), /187 (Ashdod Port), /188 (Nahshon)
and /182 (Ariel). Coast uses the frozen forecast coordinate. Both periods use
Israel Standard Time. Each downloaded source includes a four-hour buffer.

load_gauges() uses explicit minute records only. load_gauges(reconciled=True)
adds provable zeros in a separately scored sensitivity: the same station's
checked ten-minute total must equal its sum of nonnegative known increments.
An explicit null, conflicting aggregate, or absent aggregate cannot resolve
an omitted minute. This rule never allocates an unknown positive amount.
Use the preceding complete ten-minute aggregate boundary when using this
sensitivity archive for historical features; actual receipt times are unknown.
"""
import csv
from datetime import datetime, timedelta, timezone
from functools import lru_cache
import gzip
import json
import math
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / ".radar-week/spatial-gauges"
STATIONS = {
    "coast": (32.0580, 34.7588, "Tel Aviv Coast", "299", "178"),
    "bet_dagan": (32.0073, 34.8138, "Bet Dagan", "212", "54"),
    "ashdod_port": (31.8342, 34.6377, "Ashdod Port", "243", "124"),
    "nahshon": (31.8341, 34.9616, "Nahshon", "282", None),
    "ariel": (32.1056, 35.2114, "Ariel", "242", None),
    "qarne_shomeron": (32.1752, 35.0959, "Qarne Shomeron", "247", "20"),
}
WINTER = timezone(timedelta(hours=2))
PERIODS = (("202602010000", "202603010000"), ("202611230000", "202612070000"))
INTERVALS = (
    ("202601312000", "202602080000"), ("202602080000", "202602150000"),
    ("202602150000", "202602220000"), ("202602220000", "202603010400"),
    ("202611222000", "202611300000"), ("202611300000", "202612070400"),
)


def minute(key):
    return int(datetime.strptime(key, "%Y%m%d%H%M").replace(tzinfo=WINTER).timestamp()) // 60


def _packet(sid, field, start, end):
    cache = CACHE / f"{sid}-{field}-{start}-{end}.json.gz"
    if cache.exists():
        return json.loads(gzip.decompress(cache.read_bytes()))["data"]["records"]
    service = ("envista_station_data_time_range" if field == "Rain_1_min"
               else "envista_station_all_data_time_range")
    url = f"https://ims.gov.il/en/{service}/{sid}/{field}/{start}/{end}/1/W/C/M/W"
    # Retry transport errors only. Never retry quota or refusal responses.
    for _ in range(3):
        result = subprocess.run(["curl", "-fsSL", "--compressed", "--connect-timeout",
                                 "8", "--max-time", "65", url], capture_output=True)
        if result.returncode not in (6, 7, 18, 28, 35, 52, 56):
            break
    result.check_returncode()
    records = json.loads(result.stdout)["data"]["records"]
    if not isinstance(records, list) or any(r["sid"] != sid or field not in r for r in records):
        raise ValueError(f"Unexpected station response for {url}")
    CACHE.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=CACHE, delete=False) as stream:
        stream.write(gzip.compress(result.stdout, mtime=0))
        tmp = Path(stream.name)
    tmp.replace(cache)
    return records


@lru_cache(maxsize=12)
def _channel(sid, station_name, field):
    readings = {}
    for start, end in INTERVALS:
        lo, hi = minute(start), minute(end)
        for row in _packet(sid, field, start, end):
            if row["sid"] != sid or row["sname"] != station_name:
                raise ValueError(f"Station identity mismatch in {sid}/{field}: {row['sname']}")
            if field == "Rain_1_min":
                stamp = datetime.fromisoformat(row["orig_winter_date"])
                if stamp.second or stamp.microsecond or stamp.utcoffset() != timedelta(hours=2):
                    raise ValueError(f"Invalid minute timestamp {stamp}")
                t = int(stamp.timestamp()) // 60
            else:
                t = minute(row["date_for_sort"])
                if t % 10:
                    raise ValueError(f"Off-grid total for station {sid}")
            if not lo <= t <= hi:
                raise ValueError(f"Record outside requested interval in {sid}")
            amount = row[field]
            if amount in (None, "-"):
                value = None
            else:
                value = float(amount)
                if not math.isfinite(value) or value < 0:
                    raise ValueError(f"Invalid {field}: {amount}")
            if t in readings and readings[t] != value:
                raise ValueError(f"Conflicting observations: {sid}, {t}")
            readings[t] = value
    return readings


def _coast():
    bounds = [(minute(a)-240, minute(b)+240) for a,b in PERIODS]
    out = {}
    with gzip.open(ROOT/"research/32-maximum/gauge.csv.gz", "rt") as stream:
        for row in csv.DictReader(stream):
            if not ("2026-01-31" <= row["target"][:10] <= "2026-03-01" or
                    "2026-11-22" <= row["target"][:10] <= "2026-12-07"):
                continue
            t = int(datetime.fromisoformat(row["target"]).timestamp()) // 60
            if any(lo <= t < hi for lo, hi in bounds):
                out[t] = float(row["mm"])
    return out


def reconcile(explicit, totals):
    out = {t:v for t,v in explicit.items() if v is not None}
    for end, total in totals.items():
        if total is None:
            continue
        block = range(end-9, end+1)
        known = [explicit[t] for t in block if t in explicit]
        if None in known or not math.isclose(sum(known), total, rel_tol=0, abs_tol=1e-6):
            continue
        for t in block:
            if t not in out:
                out[t] = 0.
    return out


@lru_cache(maxsize=2)
def load_gauges(reconciled=False):
    gauges = {}
    for key, (lat, lon, name, minute_sid, total_sid) in STATIONS.items():
        if key == "coast":
            data = _coast()
        else:
            explicit = _channel(minute_sid, name+"_1m", "Rain_1_min")
            if reconciled and total_sid is not None:
                data = reconcile(explicit, _channel(total_sid, name, "Rain"))
            else:
                data = {t:v for t,v in explicit.items() if v is not None}
        gauges[key] = lat, lon, data
    return gauges


if __name__ == "__main__":
    for mode in (False, True):
        for name, (_, _, values) in load_gauges(mode).items():
            for a,b in PERIODS:
                lo,hi = minute(a),minute(b)
                case = [values[t] for t in range(lo,hi) if t in values]
                windows = [w for t in range(lo+5,hi-5,5)
                           if len(w := [values[i] for i in range(t-4,t+6) if i in values]) == 10]
                print("reconciled" if mode else "explicit", name, a[:8], "known minutes",
                      len(case), "wet minutes", sum(v>0 for v in case), "mm", round(sum(case),1),
                      "known peak windows", len(windows), "wet windows", sum(max(w)>0 for w in windows))
