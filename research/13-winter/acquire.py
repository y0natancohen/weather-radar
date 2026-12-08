"""Build the declared stratified and regular-schedule winter verification panels."""
from collections import Counter
from datetime import datetime, timedelta
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
sys.path[:0] = [str(RESEARCH / "07-point"), str(RESEARCH)]
import round2_collect as radar
from observations import load_minutes
from predictors import input_stamps

CACHE = HERE / "cache"
ZONE = ZoneInfo("Asia/Jerusalem")
START = datetime(2025, 1, 5, tzinfo=ZONE)
END = START + timedelta(weeks=8)
MIN = timedelta(minutes=1)


def gauges():
    folder = CACHE / "gauge"
    folder.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for i in range(8):
        a = START + timedelta(weeks=i)
        b = a + timedelta(weeks=1)
        tag = f"{a:%Y%m%d%H%M}-{b:%Y%m%d%H%M}"
        dest = folder / f"minute-{tag}.json.gz"
        if not dest.exists():
            url = "https://ims.gov.il/en/envista_station_data_time_range/299/Rain_1_min/" + tag.replace("-", "/") + "/1/W/C/M/W"
            body = subprocess.check_output(["curl", "-fsSL", "--compressed", "--max-time", "45", "--retry", "2", url])
            rows = json.loads(body)["data"]["records"]
            if not rows or any(r["sid"] != "299" for r in rows):
                raise ValueError(f"Station mismatch or empty response at {tag}")
            temp = dest.with_suffix(".part")
            temp.write_bytes(gzip.compress(body, mtime=0))
            temp.replace(dest)
        hashes[dest.name] = hashlib.sha256(dest.read_bytes()).hexdigest()
    return load_minutes(cache=folder), hashes


def sample(obs):
    counts = Counter()
    rows = []
    t = START + 70*MIN
    while t + 15*MIN < END:
        scan = radar.key(t)
        target = obs.get(t + 15*MIN)
        calendar = t.minute == 0 and t.hour % 3 == 0
        counts["eligible_clock"] += 1
        counts["calendar_clock"] += int(calendar)
        if target is None:
            counts["missing_target"] += 1
            counts["calendar_missing_target"] += int(calendar)
        else:
            history = [obs.get(t - (10+j)*MIN) for j in range(60)]
            if target > 0:
                stratum, denominator = "wet", 1
            elif None in history:
                stratum, denominator = "dry_missing_history", 30
            elif any(history):
                stratum, denominator = "dry_recent_rain", 8
            else:
                stratum, denominator = "dry_no_recent_rain", 60
            counts[stratum] += 1
            digest = hashlib.sha256(("winter13/" + scan).encode()).digest()
            chosen = int.from_bytes(digest, "big") * denominator < 2**256
            if chosen or calendar:
                rows.append(dict(scan=scan, weighted=chosen, weight=denominator if chosen else None,
                                 calendar=calendar, y=int(target>0), stratum=stratum))
        t += 5*MIN
    return rows, counts


def collect(scans):
    radar.ROOT = CACHE / "radar"
    radar.ROOT.mkdir(parents=True, exist_ok=True)
    needed = {s for k in scans for s in input_stamps(k)}
    for folder, dirs, names in os.walk(RESEARCH):
        if Path(folder) == HERE:
            dirs.clear()
            continue
        for name in names:
            if len(name) == 16 and name.endswith(".png") and name[:12] in needed:
                dest = radar.ROOT / name
                src = Path(folder) / name
                if not dest.exists() and src.is_file():
                    dest.symlink_to(src.resolve())
    log = CACHE / "transfers.jsonl"
    status = dict(json.loads(l) for l in log.read_text().splitlines()) if log.exists() else {}
    if any(r["status"] in ("403","429") for r in status.values()):
        raise RuntimeError("Previous attempt reached provider access limit")
    for _ in range(3):
        pending = sorted(k for k in needed if k not in status or status[k]["status"] not in ("ok","404","unsupported")
                         or (status[k]["status"] == "ok" and not (radar.ROOT / (k+".png")).exists()))
        if not pending:
            break
        with log.open("a", buffering=1) as stream:
            for i in range(0,len(pending),96):
                for k, result in radar.transfer(pending[i:i+96]):
                    status[k] = result
                    stream.write(json.dumps([k,result])+"\n")
    return status


def target_date(scan):
    return (datetime.strptime(scan, "%Y%m%d%H%M") + 15*MIN).date().isoformat()


def main():
    obs, hashes = gauges()
    rows, counts = sample(obs)
    design = dict(gauge_sha256=hashes, counts=counts, rows=rows)
    path = HERE / "design.json"
    if path.exists() and json.loads(path.read_text()) != design:
        raise ValueError("Design differs from frozen sample")
    radar.write_json(path, design)
    print("Design fixed", counts, len(rows), flush=True)
    states = collect(r["scan"] for r in rows)
    for row in rows:
        row["supported"] = all(states[s]["status"]=="ok" for s in input_stamps(row["scan"]))
    coverage = {}
    for membership in ("weighted", "calendar"):
        planned = [r for r in rows if r[membership]]
        supported = [r for r in planned if r["supported"]]
        coverage[membership] = {
            "planned_with_label": len(planned), "supported": len(supported),
            "wet_planned": sum(r["y"] for r in planned),
            "wet_supported": sum(r["y"] for r in supported),
            "wet_dates_planned": sorted({target_date(r["scan"]) for r in planned if r["y"]}),
            "wet_dates_supported": sorted({target_date(r["scan"]) for r in supported if r["y"]}),
            "planned_by_stratum": Counter(r["stratum"] for r in planned),
            "supported_by_stratum": Counter(r["stratum"] for r in supported),
        }
    radar.write_json(HERE/"manifest.json", dict(rows=rows, counts=counts, gauge_sha256=hashes,
        coverage=coverage, frame_sha256={k:r["sha256"] for k,r in states.items() if r["status"] == "ok"},
        design_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        frame_counts=Counter(r["status"] for r in states.values())))
    print("Final", len(rows), sum(r["supported"] for r in rows),flush=True)


if __name__ == "__main__":
    main()
