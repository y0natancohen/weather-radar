"""Fill a complete March 2025 radar calendar, excluding the DST gap, with bounded IMS requests."""
from collections import Counter
from datetime import datetime, UTC, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo
import json
import os
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "research"))
import round2_collect as radar
from frame_cache import complete

CACHE = HERE / "external-cache"
OUT = CACHE / "radar"
TZ = ZoneInfo("Asia/Jerusalem")
START = datetime(2025, 3, 1, tzinfo=TZ)
END = datetime(2025, 4, 1, tzinfo=TZ)


def inventory(keys):
    have = set()
    for folder, dirs, files in os.walk(ROOT):
        if Path(folder) == HERE or ".git" in Path(folder).parts:
            dirs.clear()
            continue
        for name in files:
            if name.removesuffix(".png") in keys and complete(Path(folder) / name):
                have.add(name.removesuffix(".png"))
    return have


def probe():
    path = CACHE / "probes.json"
    if path.exists():
        return json.loads(path.read_text())
    samples = {}
    for year in range(2021, 2027):
        for month in (1, 3, 10):
            key = f"{year}{month:02}151200"
            call = subprocess.run(["curl", "-sIL", "--max-time", "8", "-o", "/dev/null",
                                   "-w", "%{http_code}", radar.BASE + key + "_0.png"], capture_output=True)
            status = call.stdout.decode()
            samples[key] = status
            if status in {"403", "429"}:
                raise RuntimeError("Server declined additional requests")
    radar.write_json(path, samples)
    return samples


def verify_probes():
    path = CACHE / "verified-probes.json"
    if path.exists():
        return json.loads(path.read_text())
    images = CACHE / "probe-images"
    images.mkdir(exist_ok=True)
    records = {}
    for key in probe():
        dest = images / (key + ".part")
        status = subprocess.run(["curl", "-sL", "--retry", "1", "--max-time", "9",
                                 "-w", "%{http_code}", "-o", str(dest), radar.BASE + key + "_0.png"],
                                capture_output=True)
        http = status.stdout.decode()
        if http in {"429", "403"}:
            raise RuntimeError("Server declined additional metadata verification")
        result = {"status": http, "exit": status.returncode}
        if http == "200" and status.returncode == 0:
            radar.ROOT = images
            result.update(radar.validate(key, dest))
        else:
            dest.unlink(missing_ok=True)
        records[key] = result
    radar.write_json(path, records)
    return records


def quartet_coverage(initial, final):
    start = START.astimezone(UTC)
    end = END.astimezone(UTC)
    current = start + timedelta(minutes=15)
    tally = Counter()
    while current < end:
        if current.astimezone(TZ).utcoffset() != (current - timedelta(minutes=15)).astimezone(TZ).utcoffset():
            current += timedelta(minutes=5)
            continue
        keys = {radar.key((current - timedelta(minutes=offset)).astimezone(TZ)) for offset in (0, 5, 10, 15)}
        tally["possible_origins_within_month"] += 1
        tally["initial_named_quartets"] += keys <= initial
        tally["final_named_quartets"] += keys <= final
        current += timedelta(minutes=5)
    return dict(tally)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    radar.ROOT = OUT
    begin, end = START.astimezone(UTC), END.astimezone(UTC)
    keys = {radar.key((begin + timedelta(minutes=i)).astimezone(TZ))
            for i in range(0, int((end - begin).total_seconds()/60), 5)}
    have = inventory(keys)
    records = {}
    log = CACHE / "receipts.jsonl"
    if log.exists():
        for line in log.read_text().splitlines():
            k, receipt = json.loads(line)
            records[k] = receipt
    for k in list(records):
        if records[k]["status"]=="ok" and not complete(OUT/(k+".png")):
            del records[k]
    if any(v["status"] in {"403", "429"} for v in records.values()):
        raise RuntimeError("Server declined previous request")
    print("schedule", len(keys), "preexisting", len(have), flush=True)
    with log.open("a", buffering=1) as f:
        for _ in range(2):
            pending = sorted(k for k in keys - have if k not in records or records[k]["status"] not in {"404", "ok", "unsupported"})
            for start in range(0, len(pending), 96):
                for k, receipt in radar.transfer(pending[start:start+96]):
                    records[k] = receipt
                    f.write(json.dumps([k, receipt])+"\n")
                if start % 960 == 0:
                    print(start, "of", len(pending), "loaded",len(list(OUT.glob("*.png"))), flush=True)
    observations = probe()
    report = dict(source="https://ims.gov.il/en/node/179", publicly_documented="Last month via permissioned product download; historical bulk on request.",
                  standalone_png_metadata=observations, validated_metadata=verify_probes(), start=START.isoformat(), end_exclusive=END.isoformat(),
                  schedule=len(keys), preexisting=len(have), fetched_status=Counter(v["status"] for v in records.values()),
                  possible_sequences=quartet_coverage(have, have | {k for k,v in records.items() if v["status"]=="ok"}),
                  valid_new=len(list(OUT.glob("*.png"))), sha256_records="external-cache/receipts.jsonl")
    radar.write_json(HERE / "external.json", report)
    print(report, flush=True)

if __name__ == "__main__":
    main()
