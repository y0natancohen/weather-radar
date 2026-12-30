"""Merge raw coastal minute-gauge readings and acquire every date in the known radar era."""
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import csv
from datetime import UTC, date, datetime, timedelta, timezone
import gzip
import json
import math
from hashlib import sha256
import os
from pathlib import Path
import re
import threading
from time import sleep
import subprocess
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CACHE = HERE / "gauge-cache"
LOCAL = ZoneInfo("Asia/Jerusalem")
WINTER = timezone(timedelta(hours=2))
DAY = timedelta(days=1)
CENSUS_START = date(2023, 12, 1)
MODERN_DATABASE_START = date(2021, 12, 1)
VERIFY = re.compile(r"[0-9]{8}T[0-9]+Z-[a-f0-9]{64}\.json\.gz")
FILENAME = re.compile(r"minute-(\d{12})-(\d{12})\.json\.gz")
RADAR = re.compile(r"(\d{12})\.png")
ENDPOINT = "https://ims.gov.il/en/envista_station_data_time_range/299/Rain_1_min"


STOP = threading.Event()


def fetch(bounds):
    lo, hi = bounds
    name = f"minute-{lo:%Y%m%d%H%M}-{hi:%Y%m%d%H%M}.json.gz"
    path = CACHE / name
    if path.exists():
        return
    url = f"{ENDPOINT}/{lo:%Y%m%d%H%M}/{hi:%Y%m%d%H%M}/1/W/C/M/W"
    for attempt in range(10):
        if STOP.is_set():
            raise RuntimeError("Station acquisition has been halted")
        response = subprocess.run(["curl", "-4", "-sSL", "--connect-timeout", "8", "--max-time", "70",
                                   "--write-out", "\n%{http_code}", url], capture_output=True)
        body, status = response.stdout.rsplit(b"\n", 1)
        if status in (b"403", b"429"):
            STOP.set()
            raise RuntimeError(f"IMS declined station acquisition with HTTP {status.decode()}")
        if response.returncode == 0 and status == b"200":
            break
        if response.returncode not in (6, 7, 18, 28, 35, 52, 56) and status not in (b"500", b"502", b"503", b"504"):
            raise RuntimeError(f"IMS station request failed at {url}: curl {response.returncode}, HTTP {status!r}")
        if attempt == 9:
            raise RuntimeError(f"IMS station request exhausted at {url}: curl {response.returncode}, HTTP {status!r}")
        sleep(min(2**attempt, 8))
    rows = json.loads(body)["data"]["records"]
    if any(row["sid"] != "299" for row in rows):
        raise ValueError(f"Unexpected station at {url}")
    tmp = path.with_suffix(".part")
    tmp.write_bytes(gzip.compress(body, mtime=0))
    tmp.replace(path)


def inventory():
    files, scan_days = [], set()
    for folder, dirs, names in os.walk(ROOT):
        if ".git" in dirs:
            dirs.remove(".git")
        for name in names:
            m = RADAR.fullmatch(name)
            if m:
                scan_days.add(m[1][:8])
            elif FILENAME.fullmatch(name) or (Path(folder).name == "verification" and VERIFY.fullmatch(name)):
                files.append(Path(folder) / name)
    return sorted(files), {datetime.strptime(d, "%Y%m%d").date() for d in scan_days}


def merge(files, *, source_root=ROOT):
    values, covered, sources = {}, set(), []
    for path in files:
        relative = path.relative_to(source_root)
        if "inland" in relative.parts:
            continue
        with gzip.open(path, "rt") as f:
            packet = json.load(f)
        m = FILENAME.fullmatch(path.name)
        if m is None:
            if not packet["receipt"]["ok"]:
                continue
            body = packet["body"].encode()
            if sha256(body).hexdigest() != packet["receipt"]["sha256"]:
                raise ValueError(f"Invalid verification receipt {path.name}")
            packet = json.loads(body)
        records = packet["data"]["records"]
        if records and records[0]["sid"] != "299":
            continue
        if m:
            a, b = [datetime.strptime(x, "%Y%m%d%H%M") for x in m.groups()]
            d = a.date() + (DAY if a.time() != datetime.min.time() else timedelta(0))
            while d < b.date():
                covered.add(d)
                d += DAY
        sources.append(str(relative))
        for row in records:
            if row["sid"] != "299":
                raise ValueError(f"Mixed stations in {path}")
            value = row["Rain_1_min"]
            if value in (None, "-"):
                continue
            if type(value) not in (int,float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"Invalid gauge reading in {path}")
            stamp = datetime.fromisoformat(row["orig_winter_date"])
            if stamp.second or stamp.microsecond or stamp.utcoffset() not in (timedelta(hours=2),timedelta(hours=3)):
                raise ValueError(f"Timestamp precision or timezone in {path}")
            # IMS minute feed encodes fixed UTC+2 wall time even for daylight-saving suffixes.
            key = int(stamp.replace(tzinfo=WINTER).timestamp())
            if key in values and values[key] != value:
                raise ValueError(f"Conflicting readings at {stamp} in {path}")
            values[key] = value
    return values, covered, sources


def save(values, sources, days, requests):
    if not values:
        raise ValueError("No gauge observations")
    path = HERE / "gauge.csv.gz"
    tmp = path.with_suffix(".part")
    now = int(datetime.now(UTC).timestamp())
    if any(t > now for t in values):
        raise ValueError("Gauge observation after acquisition time")
    with gzip.open(tmp, "wt", compresslevel=3) as f:
        writer = csv.writer(f)
        writer.writerow(["target", "mm"])
        for t, mm in sorted(values.items()):
            writer.writerow([datetime.fromtimestamp(t, UTC).isoformat(), mm])
    tmp.replace(path)
    calendar_days = Counter()
    wet_days = Counter()
    for t, mm in values.items():
        d = datetime.fromtimestamp(t, LOCAL).date()
        calendar_days[d] += 1
        wet_days[d] += mm > 0
    years = sorted({d.year for d in calendar_days})
    annual = {str(y):dict(observed_minutes=sum(n for d,n in calendar_days.items() if d.year==y),
                          observed_days=sum(d.year==y for d in calendar_days),
                          wet_minutes=sum(n for d,n in wet_days.items() if d.year==y),
                          wet_days=sum(d.year==y and n>0 for d,n in wet_days.items())) for y in years}
    cutoff = int(datetime.combine(CENSUS_START, datetime.min.time(), WINTER).timestamp())
    sections = {}
    for name, lo, hi in (("radar_era_census", cutoff, max(values) + 60),
                         ("earlier_gauge_archives", min(values), cutoff)):
        by_class = Counter()
        days_by_class = [set() for _ in range(5)]
        observed = 0
        for stamp, mm in values.items():
            if not lo <= stamp < hi:
                continue
            observed += 1
            if stamp - 120 < lo or stamp + 120 >= hi:
                continue
            neighbors = [values.get(stamp + offset) for offset in (-120, -60, 60, 120)]
            if None in neighbors:
                continue
            ticks = round((sum(neighbors) + mm)*10)
            label = 0 if mm == 0 else 1 if ticks == 1 else 2 if ticks == 2 else 3 if ticks <= 6 else 4
            by_class[label] += 1
            days_by_class[label].add(datetime.fromtimestamp(stamp, LOCAL).date())
        sections[name] = dict(observed_minutes=observed, classes=[by_class[i] for i in range(5)],
                              class_days=[len(d) for d in days_by_class],
                              missing_centered_window=observed-sum(by_class.values()))
        if name == "radar_era_census":
            sections[name]["observed_share_to_last_observation"] = observed / ((hi - lo) // 60)
    info = dict(missing_readings="Nulls, dashes, and absent minutes remain unknown.", historical_bulk=historical_bulk(), gauge_only=sections, class_order=["Dry", "Very light", "Light", "Moderate", "Heavy"],
                annual=annual, station="299", unit="mm in one minute", observations=len(values),
                wet=sum(v>0 for v in values.values()), first_utc=datetime.fromtimestamp(min(values),UTC).isoformat(),
                last_utc=datetime.fromtimestamp(max(values),UTC).isoformat(), sources=sources,
                radar_local_days=len(days), census_start=str(CENSUS_START),
                modern_database_start=str(MODERN_DATABASE_START),
                completed_backfills=sorted(p.name for p in CACHE.glob("minute-*.json.gz")),
                requested_backfills=[[str(a),str(b)] for a,b in requests])
    (HERE/"gauge-inventory.json").write_text(json.dumps(info, indent=2)+"\n")
    print("Gauge output:", len(values),len(sources), "sources", flush=True)


def historical_bulk():
    resource = "4d3d86b7-e3a8-4e67-844f-ca5d4bb56052"
    base = "https://data.gov.il/api/3/action/datastore_search?resource_id=" + resource
    entries, stamps, ids = [], set(), set()
    offset, total = 0, None
    while total is None or offset < total:
        cache = CACHE / f"bulk-299-{offset}.json.gz"
        if not cache.exists():
            url = f"{base}&limit=3000&offset={offset}&sort=_id%20asc"
            raw = subprocess.check_output(["curl", "-fsSL", "--max-time", "45", url])
            if not json.loads(raw)["success"]:
                raise ValueError(f"Historical rainfall inventory failed at offset {offset}")
            part = cache.with_suffix(".part")
            part.write_bytes(gzip.compress(raw, mtime=0))
            part.replace(cache)
        packet = json.load(gzip.open(cache, "rt"))["result"]
        if packet["resource_id"] != resource or packet["total_was_estimated"] or (total is not None and total != packet["total"]):
            raise ValueError("Changed historical gauge table")
        total = packet["total"]
        if not packet["records"]:
            raise ValueError("Historical page unexpectedly empty")
        for r in packet["records"]:
            if r["Station"] != "TEL AVIV COAST_1m":
                raise ValueError("Wrong station in historical gauge table")
            day = datetime.strptime(r["Date"], "%d/%m/%Y")
            time_str = r["Time"]
            if time_str == "24:00:00":
                stamp = day + DAY
            else:
                stamp = datetime.combine(day.date(),datetime.strptime(time_str, "%H:%M").time())
            a, b = [float(r[name]) for name in ("Rain (mm/1min)", "Calibrated Rain (mm/1min)")]
            if not all(math.isfinite(x) and x>=0 for x in (a,b)) or stamp in stamps or r["_id"] in ids:
                raise ValueError(f"Invalid historical measurement {r['_id']}")
            stamps.add(stamp)
            ids.add(r["_id"])
            entries.append((stamp, a, b))
        offset += len(packet["records"])
    if len(entries) != total:
        raise ValueError("Historical API count does not reconcile")
    with gzip.open(CACHE/"historical-bulk.csv.gz", "wt") as f:
        out = csv.writer(f)
        out.writerow(["published_wall_minute", "raw_mm", "calibrated_mm"])
        out.writerows((t.isoformat(),a,b) for t,a,b in sorted(entries))
    by_minute = {stamp:mm for stamp,mm,_ in entries}
    totals_dir = ROOT/"research"/"24-stations"/"work"/"2021"/"ten-minute"
    groups = {"winter_2021": sorted(totals_dir.glob("*.json.gz"))}
    for packet in sorted(CACHE.glob("bulk-clock-check-*.json.gz")):
        groups[packet.stem] = [packet]
    checks = {}
    for group, packets in groups.items():
        totals = {}
        for packet in packets:
            for row in json.load(gzip.open(packet,"rt"))["data"]["records"]:
                if row["sid"] != "178":
                    raise ValueError("Unexpected ten-minute station in gauge clock audit")
                if row["Rain"] in (None,"-"):
                    continue
                t = datetime.strptime(row["date_for_sort"], "%Y%m%d%H%M")
                if group != "winter_2021" and t.strftime("%Y%m%d") != packet.name.split("-")[-1][:8]:
                    continue
                mm = float(row["Rain"])
                if t in totals and totals[t] != mm:
                    raise ValueError(f"Conflicting ten-minute totals at {t}")
                totals[t] = mm
        checks[group] = Counter()
        for t, mm in totals.items():
            measured = sum(by_minute.get(t-timedelta(minutes=i), 0) for i in range(10))
            if mm>0 or measured>0:
                checks[group]["wet_blocks"] += 1
                checks[group]["matching_wet_blocks"] += int(abs(mm-measured)<0.01)
    return dict(source=base, records=total, ten_minute_crosschecks=checks, dates=len({t.date() for t in stamps}),
                written_zeros=sum(a==0 for _,a,_ in entries),
                calibrated_differs=sum(a!=b for _,a,b in entries),
                first=min(stamps).isoformat(), last=max(stamps).isoformat(),
                file="gauge-cache/historical-bulk.csv.gz", omitted_minutes="unknown",
                time="Published wall time. Retained separately; one of two ten-minute crosschecks failed.")

def main():
    CACHE.mkdir(exist_ok=True)
    files, days = inventory()
    values, covered, sources = merge(files)
    # The largest lead and a daylight-saving offset can cross the radar filename's civil day.
    needed = {d+delta*DAY for d in days for delta in (-1,0,1)}
    today = datetime.now(WINTER).date()
    needed.update(MODERN_DATABASE_START + i*DAY for i in range((today - MODERN_DATABASE_START).days + 1))
    missing = sorted(d for d in needed-covered if d <= today)
    batches = []
    for d in missing:
        if batches and d==batches[-1][1] and (d-batches[-1][0]).days<14:
            batches[-1]=(batches[-1][0], d+DAY)
        else:
            batches.append((d,d+DAY))
    print("Backfills",len(batches),flush=True)
    save(values,sources,days,batches)
    if batches:
        with ThreadPoolExecutor(2) as executor:
            list(executor.map(fetch,batches))
        files, days = inventory()
        values, _, sources = merge(files)
        save(values,sources,days,batches)


if __name__ == "__main__":
    main()
