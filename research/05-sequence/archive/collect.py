"""Freeze the calendar-registered November 2024–January 2025 IMS archive without model scoring."""
import fcntl
import hashlib
import json
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import round2_collect as archive
from prepare import stamps


OUT = Path(__file__).resolve().parent
CACHE = OUT / "cache"


def collect(supplemental):
    archive.ROOT = CACHE
    manifest = OUT / ("supplemental-manifest.json" if supplemental else "manifest.json")
    if manifest.exists():
        return
    start = datetime(2024,11,10)
    times = [start + timedelta(hours=6 * n) for n in range(1, 224)]
    def targets(t):
        if supplemental:
            return [t + timedelta(minutes=n) for n in (20, 25)]
        return stamps(t)
    origins = {archive.key(t): [archive.key(s) for s in targets(t)] for t in times}
    frames = sorted({f for row in origins.values() for f in row})
    statuses = {}
    with (CACHE / ("supplemental-transfers.jsonl" if supplemental else "transfers.jsonl")).open("a+", buffering=1) as log:
        log.seek(0)
        for line in log:
            row = json.loads(line)
            statuses[row["frame"]] = row["result"]
        for _ in range(3):
            pending = [k for k in frames if k not in statuses or statuses[k]["status"] not in ("ok", "unsupported", "404")]
            for n in range(0, len(pending), 128):
                for k, result in archive.transfer(pending[n:n + 128]):
                    statuses[k] = result
                    print(json.dumps(dict(frame=k, utc=archive.timestamp(), result=result)), file=log)
    for k, record in statuses.items():
        if record["status"] == "ok" and hashlib.sha256((CACHE / (k + ".png")).read_bytes()).hexdigest() != record["sha256"]:
            raise ValueError(f"Frame changed before freeze {k}")
    usable = [t for t, keys in origins.items() if all(statuses[k]["status"] == "ok" for k in keys)]
    archive.write_json(manifest, dict(frozen_utc=archive.timestamp(), frames=statuses, origins=origins, usable=usable,
                                     source=archive.BASE, timezone="Asia/Jerusalem"))
    print(len(usable), "/", len(origins), dict(Counter(s["status"] for s in statuses.values())))


if __name__ == "__main__":
    CACHE.mkdir(exist_ok=True)
    with (CACHE / "collector.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        collect(False)
        collect(True)
