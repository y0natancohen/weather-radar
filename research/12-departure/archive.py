"""Acquire an outcome-independent historical panel without inspecting rain labels."""
from collections import Counter
from datetime import datetime, timedelta, timezone
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import round2_collect as radar

LOCAL = ZoneInfo("Asia/Jerusalem")
STANDARD = timezone(timedelta(hours=2))
CACHE = HERE / "cache"
START = datetime(2025, 4, 1, tzinfo=LOCAL)


def acquire():
    radar.ROOT = CACHE / "radar"
    radar.ROOT.mkdir(exist_ok=True, parents=True)
    schedule = {}
    for day in range(28):
        for slot in range(6):
            t = START + timedelta(days=day, hours=slot*4+1, minutes=5*((day+slot)%12))
            schedule[radar.key(t)] = [radar.key(t - timedelta(minutes=i)) for i in (15,10,5,0)]
    required = sorted({s for stamps in schedule.values() for s in stamps})
    log = CACHE / "transfers.jsonl"
    status = dict(json.loads(line) for line in log.read_text().splitlines()) if log.exists() else {}
    if any(r["status"] in ("403", "429") for r in status.values()):
        raise RuntimeError("Previous batch hit provider access or rate limit")
    pending = [s for s in required if s not in status or status[s]["status"] not in ("ok","404","unsupported")
               or (status[s]["status"] == "ok" and not (radar.ROOT / (s+".png")).exists())]
    with log.open("a") as stream:
        for i in range(0,len(pending),48):
            for k, result in radar.transfer(pending[i:i+48]):
                status[k] = result
                stream.write(json.dumps([k,result])+"\n")
                stream.flush()
    gauge = CACHE / "gauge"
    gauge.mkdir(exist_ok=True)
    digests = {}
    for week in range(4):
        a = (START + timedelta(days=week*7)).astimezone(STANDARD)
        b = a + timedelta(days=7)
        tag = f"{a:%Y%m%d%H%M}-{b:%Y%m%d%H%M}"
        path = gauge / f"minute-{tag}.json.gz"
        if not path.exists():
            url = "https://ims.gov.il/en/envista_station_data_time_range/299/Rain_1_min/"+tag.replace("-","/")+"/1/W/C/M/W"
            raw = subprocess.check_output(["curl","-fsSL","--max-time","45","--retry","2",url])
            rows = json.loads(raw)["data"]["records"]
            if not rows or any(r["sid"] != "299" or "Rain_1_min" not in r for r in rows):
                raise ValueError(f"Unexpected gauge records in {tag}")
            part = path.with_suffix(".part")
            part.write_bytes(gzip.compress(raw, mtime=0))
            part.replace(path)
        digests[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    supported = [s for s,frames in schedule.items() if all(status[f]["status"]=="ok" for f in frames)]
    report = dict(scheduled=len(schedule), supported=len(supported), gauge_sha256=digests,
                  frame_counts=Counter(status[k]["status"] for k in required), accepted=supported,
                  schedule=schedule)
    radar.write_json(HERE/"archive-manifest.json", report)
    print(report["scheduled"],report["supported"],report["frame_counts"])


if __name__ == "__main__":
    acquire()
