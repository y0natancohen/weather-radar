"""Collect the two registered forward clocks and publish each verified radar day atomically."""
from collections import Counter, defaultdict
from datetime import datetime, timedelta
import fcntl
import gzip
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
spec = importlib.util.spec_from_file_location("census_acquisition", RESEARCH / "15-census/acquire.py")
archive = importlib.util.module_from_spec(spec)
spec.loader.exec_module(archive)
CACHE = HERE / "cache"
DAYS = CACHE / "days"
RADAR = CACHE / "radar"
GAUGE = CACHE / "gauge"
ZONE = ZoneInfo("Asia/Jerusalem")
PERIODS = {
    "january": (datetime(2026,1,19,tzinfo=ZONE), datetime(2026,2,1,tzinfo=ZONE)),
    "march": (datetime(2026,3,1,tzinfo=ZONE), datetime(2026,3,16,tzinfo=ZONE)),
}
MIN = timedelta(minutes=1)


def gauges():
    GAUGE.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for start, end in PERIODS.values():
        left = start
        while left < end:
            right = min(end, left + timedelta(weeks=1))
            if left.utcoffset() != timedelta(hours=2) or right.utcoffset() != timedelta(hours=2):
                raise ValueError("Forward station extracts require winter UTC+02 wall time")
            tag = f"{left:%Y%m%d%H%M}-{right:%Y%m%d%H%M}"
            path = GAUGE / f"minute-{tag}.json.gz"
            if not path.exists():
                candidates = [p for p in RESEARCH.glob("**/"+path.name) if p != path]
                if candidates:
                    path.symlink_to(candidates[0].resolve())
                else:
                    url = "https://ims.gov.il/en/envista_station_data_time_range/299/Rain_1_min/"+tag.replace("-","/")+"/1/W/C/M/W"
                    body = subprocess.check_output(["curl","-fsSL","--compressed","--max-time","45","--retry","2",url])
                    records = json.loads(body)["data"]["records"]
                    if not records or any(r["sid"] != "299" or "Rain_1_min" not in r for r in records):
                        raise ValueError(f"Invalid coastal gauge records {tag}")
                    tmp = path.with_suffix(".part")
                    tmp.write_bytes(gzip.compress(body,mtime=0))
                    tmp.replace(path)
            hashes[path.name] = archive.digest(path)
            left = right
    if set(p.name for p in GAUGE.glob("minute-*.json.gz")) != set(hashes):
        raise ValueError("Unexpected gauge cache membership")
    return archive.load_minutes(cache=GAUGE), hashes


def schedule(obs):
    days = defaultdict(list)
    for period,(start,end) in PERIODS.items():
        t = start + 70 * MIN
        while t + 15 * MIN < end:
            scan = archive.radar.key(t)
            target = t + 15*MIN
            amount = obs.get(target)
            y = int(amount > 0) if amount is not None else None
            history = [obs.get(t - (10+j)*MIN) for j in range(60)]
            if amount is None:
                stratum = "missing_target"
            elif y:
                stratum = "wet"
            elif None in history:
                stratum = "dry_missing_history"
            else:
                stratum = "dry_recent_rain" if any(history) else "dry_no_recent_rain"
            days[target.strftime("%Y%m%d")].append(dict(scan=scan, y=y, stratum=stratum,
                weighted=False, weight=None, calendar=False, period=period))
            t += 5*MIN
    if len(days) != 28 or sum(map(len,days.values())) != 8030:
        raise ValueError("Forward schedule changed")
    return days


def main():
    obs,gauge_hashes = gauges()
    days = schedule(obs)
    RADAR.mkdir(exist_ok=True)
    DAYS.mkdir(exist_ok=True)
    archive.HERE, archive.RADAR, archive.radar.ROOT = HERE, RADAR, RADAR
    stamps = {r["scan"]:archive.input_stamps(r["scan"]) for rows in days.values() for r in rows}
    required = set().union(*stamps.values())
    states = archive.seed(required)
    log = CACHE / "transfers.jsonl"
    if log.exists():
        for key,result in map(json.loads,log.read_text().splitlines()):
            if result["status"] in ("403","429"):
                raise RuntimeError("Provider access limit from earlier run")
            path = RADAR / (key+".png")
            if result["status"] != "ok" or path.is_file() and archive.digest(path)==result["sha256"]:
                states[key] = result
    print("Initial frame states",Counter(s["status"] for s in states.values()),"needed",len(required),flush=True)
    with log.open("a", buffering=1) as stream:
        for day, rows in days.items():
            needed = {k for row in rows for k in stamps[row["scan"]]}
            for attempt in range(5):
                pending = sorted(k for k in needed if k not in states or states[k]["status"] not in archive.TERMINAL)
                if not pending:
                    break
                for i in range(0,len(pending),96):
                    for key,result in archive.radar.transfer(pending[i:i+96]):
                        stream.write(json.dumps([key,result])+"\n")
                        states[key] = result
            if any(states[k]["status"] not in archive.TERMINAL for k in needed):
                raise RuntimeError(f"Unresolved radar state on {day}")
            for row in rows:
                row["supported"] = all(states[k]["status"]=="ok" for k in stamps[row["scan"]])
            hashes = {k:states[k]["sha256"] for k in needed if states[k]["status"]=="ok"}
            archive.radar.write_json(DAYS/(day+".json"),dict(rows=rows,frame_sha256=hashes))
            print(day,sum(r["supported"] for r in rows),len(rows),flush=True)
    all_rows = [row for rows in days.values() for row in rows]
    hashes = {k:states[k]["sha256"] for k in required if states[k]["status"]=="ok"}
    if any(archive.digest(RADAR/(k+".png")) != sha for k,sha in hashes.items()):
        raise ValueError("Radar hash changed before manifest freeze")
    final=dict(rows=all_rows, gauge_sha256=gauge_hashes, frame_sha256=hashes,
        periods={k:[a.date().isoformat(),b.date().isoformat()] for k,(a,b) in PERIODS.items()},
        frame_counts=Counter(states[k]["status"] for k in required),
        day_sha256={p.name:archive.digest(p) for p in sorted(DAYS.glob("*.json"))})
    archive.radar.write_json(HERE/"manifest.json",final)
    print("Final",final["frame_counts"],flush=True)


def compare_gauge_totals():
    sys.path.insert(0, str(RESEARCH/"08-point"))
    import new_epoch

    new_epoch.CACHE = CACHE/"ten-minute"
    new_epoch.CACHE.mkdir(exist_ok=True)
    new_epoch.DATES = {k:(a.date().isoformat(), b.date().isoformat()) for k,(a,b) in PERIODS.items()}
    obs, _ = gauges()
    results = new_epoch.audit_gauge(obs)
    archive.radar.write_json(CACHE/"gauge-check.json", results)
    print(results)


if __name__ == "__main__" and sys.argv[1:] == ["--compare-gauge-totals"]:
    compare_gauge_totals()
elif __name__ == "__main__":
    CACHE.mkdir(parents=True,exist_ok=True)
    with (CACHE/"acquisition.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
