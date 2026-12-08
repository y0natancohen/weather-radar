"""Acquire all four-frame input sequences for the registered winter clock, with resumable day manifests."""
from collections import Counter, defaultdict
from datetime import datetime, timedelta
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
sys.path[:0] = [str(RESEARCH / "07-point"), str(RESEARCH)]
import round2_collect as radar
from observations import load_minutes
from predictors import input_stamps

CACHE = HERE / "cache"
RADAR = CACHE / "radar"
DAYS = CACHE / "days"
OLD = RESEARCH / "13-winter"
MINUTE = timedelta(minutes=1)
BEGIN = datetime(2025, 1, 5, tzinfo=ZoneInfo("Asia/Jerusalem"))
END = BEGIN + timedelta(weeks=8)
TERMINAL = {"ok", "unsupported", "404"}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def schedule():
    old = json.loads((OLD / "manifest.json").read_text())
    gauge = OLD / "cache/gauge"
    for name, sha in old["gauge_sha256"].items():
        if digest(gauge / name) != sha:
            raise ValueError(f"Gauge data changed in {name}")
    if set(old["gauge_sha256"]) != {p.name for p in gauge.glob("minute-*.json.gz")}:
        raise ValueError("Gauge archive membership changed")
    obs = load_minutes(cache=gauge)
    kept = {r["scan"]:r for r in old["rows"]}
    days = defaultdict(list)
    t = BEGIN + 70 * MINUTE
    while t + 15 * MINUTE < END:
        scan = radar.key(t)
        target = t + 15 * MINUTE
        label = obs.get(target)
        history = [obs.get(t - (10+j)*MINUTE) for j in range(60)]
        y = int(label > 0) if label is not None else None
        if label is None:
            stratum = "missing_target"
        elif y:
            stratum = "wet"
        elif None in history:
            stratum = "dry_missing_history"
        elif any(history):
            stratum = "dry_recent_rain"
        else:
            stratum = "dry_no_recent_rain"
        prior = kept.get(scan)
        if prior and (prior["stratum"] != stratum or prior["y"] != y):
            raise ValueError(f"Old target or stratum changed: {scan}")
        days[target.strftime("%Y%m%d")].append(dict(scan=scan,y=y,stratum=stratum,
            weighted=prior["weighted"] if prior else False, weight=prior["weight"] if prior else None,
            calendar=t.minute == 0 and t.hour % 3 == 0))
        t += 5 * MINUTE
    if len(days)!=56 or sum(map(len,days.values()))!=16111:
        raise ValueError("Invalid winter schedule")
    return days, old


def seed(required):
    paths, logs = {}, []
    for folder, dirs, files in os.walk(RESEARCH):
        if Path(folder)==HERE:
            dirs.clear()
            continue
        for name in files:
            if name == "transfers.jsonl":
                logs.append(Path(folder)/name)
            elif name.endswith(".png") and name[:-4] in required:
                paths.setdefault(name[:-4],Path(folder)/name)
    states, known = {}, defaultdict(set)
    for log in logs:
        for line in log.read_text().splitlines():
            record = json.loads(line)
            if isinstance(record, list):
                k, result = record
            elif "frame" in record and "result" in record:
                k, result = record["frame"], record["result"]
            else:
                continue
            if k not in required:
                continue
            if result["status"] in ("404","unsupported"):
                states[k] = result
            elif result["status"] == "ok":
                known[k].add(result["sha256"])
    for k, src in paths.items():
        if not src.is_file():
            continue
        dest = RADAR/(k+".png")
        if not dest.exists():
            dest.symlink_to(src.resolve())
        value = digest(dest)
        if value in known[k]:
            states[k] = dict(status="ok", sha256=value)
        else:
            states[k] = radar.validate(k,dest)
    return states


def main():
    radar.ROOT = RADAR
    RADAR.mkdir(parents=True,exist_ok=True)
    DAYS.mkdir(exist_ok=True)
    days, old = schedule()
    stamps = {r["scan"]:input_stamps(r["scan"]) for rows in days.values() for r in rows}
    required = {k for group in stamps.values() for k in group}
    states = seed(required)
    log = CACHE/"transfers.jsonl"
    if log.exists():
        for k, result in map(json.loads, log.read_text().splitlines()):
            if result["status"] in ("403","429"):
                raise RuntimeError("Previous transfer hit an access limit")
            if result["status"] != "ok" or ((RADAR/(k+".png")).exists() and digest(RADAR/(k+".png"))==result["sha256"]):
                states[k] = result
    print("Reused frame states",Counter(r["status"] for r in states.values()),"required",len(required),flush=True)
    all_rows = []
    with log.open("a",buffering=1) as stream:
        for day, rows in days.items():
            inputs = {k for r in rows for k in stamps[r["scan"]]}
            for attempt in range(5):
                missing = sorted(k for k in inputs if k not in states or states[k]["status"] not in TERMINAL)
                if not missing:
                    break
                for i in range(0,len(missing),96):
                    for k, result in radar.transfer(missing[i:i+96]):
                        stream.write(json.dumps([k,result])+"\n")
                        states[k]=result
            if any(states[k]["status"] not in TERMINAL for k in inputs):
                raise RuntimeError(f"Unresolved radar transfers for {day}; rerun with retained files")
            for row in rows:
                row["supported"] = all(states[k]["status"]=="ok" for k in stamps[row["scan"]])
            sha = {k:states[k]["sha256"] for k in inputs if states[k]["status"]=="ok"}
            radar.write_json(DAYS/(day+".json"), dict(rows=rows,frame_sha256=sha))
            all_rows.extend(rows)
            print(day, sum(r["supported"] for r in rows), "/", len(rows),flush=True)
    groups = {}
    for stratum in sorted({row["stratum"] for row in all_rows}):
        members = [row for row in all_rows if row["stratum"] == stratum]
        groups[stratum] = dict(planned=len(members), supported=sum(row["supported"] for row in members))
    previous={r["scan"]:r for r in old["rows"]}
    changed=[r["scan"] for r in all_rows if r["scan"] in previous and r["supported"]!=previous[r["scan"]]["supported"]]
    radar.write_json(HERE/"manifest.json",dict(rows=all_rows,frame_sha256={k:states[k]["sha256"] for k in required if states[k]["status"]=="ok"},
        gauge_sha256=old["gauge_sha256"],coverage=groups,frame_counts=Counter(states[k]["status"] for k in required),
        previous_support_changed=changed,day_sha256={p.name:digest(p) for p in sorted(DAYS.glob("*.json"))}))
    print("Final",groups,flush=True)


if __name__ == "__main__":
    CACHE.mkdir(exist_ok=True)
    with (CACHE/"acquisition.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
