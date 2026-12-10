"""Preserve station snapshots and backfill radar for the short independent city panel."""

import csv
import gzip
import json
import sys
from datetime import datetime, timedelta

from sources import CACHE, ROOT, WINTER

sys.path.insert(0, str(ROOT / "research"))
import round2_collect as collector


def municipal():
    with (CACHE / "municipal.csv").open() as f:
        rows = list(csv.DictReader(f))
    metadata = {r["map_station_id"]: r for r in rows}
    records = {(r["interval_end_local"], r["map_station_id"]): r for r in rows}
    latest = json.loads((CACHE / "municipal-second.json").read_text())["data"][
        "hourly_observations_map"
    ]
    conflicts = 0
    for stamp, stations in latest.items():
        t = datetime.fromisoformat(stamp).replace(tzinfo=WINTER).isoformat()
        for key, meta in metadata.items():
            val = stations.get(key, {}).get("Rain")
            if val is None:
                continue
            prior = records.get((t, key))
            if (
                prior
                and prior["rain_mm_10min"]
                and float(prior["rain_mm_10min"]) != float(val)
            ):
                conflicts += 1
            records[t, key] = {**meta, "interval_end_local": t, "rain_mm_10min": val}
    path = ROOT / "research/47-gauge-fusion/municipal.csv.gz"
    with gzip.open(path, "wt", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(records[k] for k in sorted(records))
    print("Overlapping revised readings", conflicts, flush=True)


def scans():
    collector.ROOT = CACHE / "scans"
    collector.ROOT.mkdir(exist_ok=True)
    start = datetime(2026, 12, 7, 14)
    end = datetime(2026, 12, 9, 13, 30)
    keys = [
        (start + timedelta(minutes=m)).strftime("%Y%m%d%H%M")
        for m in range(0, int((end - start).total_seconds() / 60), 5)
    ]
    with (CACHE / "scan-receipts.jsonl").open("a") as f:
        for i in range(0, len(keys), 20):
            for k, receipt in collector.transfer(keys[i : i + 20]):
                f.write(json.dumps([k, receipt]) + "\n")


if __name__ == "__main__":
    municipal()
    scans()
