"""Fill the continuous late-season calendar from IMS without modifying the collection."""

import argparse
import gzip
import json
import sys
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

R = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R / "32-maximum"), str(R)]
import gauge
import round2_collect as radar

ZONE = ZoneInfo("Asia/Jerusalem")
START = datetime(2026, 11, 23, tzinfo=ZONE)


def recover(root, archive):
    with gzip.open(root / "ledger.gz") as stream:
        ledger = json.loads(stream.readline())
    end = int(datetime(2026, 12, 30, 7, 40, tzinfo=ZONE).timestamp())
    gauge.CACHE = root / "minutes"
    gauge.CACHE.mkdir(exist_ok=True)
    gauge.fetch((datetime(2026, 12, 30), datetime(2026, 12, 30, 7, 41)))
    last = datetime(2026, 12, 20)
    lo = datetime(2026, 12, 6)
    while lo < last:
        hi = min(lo + timedelta(days=7), last)
        gauge.fetch((lo, hi))
        lo = hi
    index = json.loads((archive / "index.json").read_bytes())
    have = {v["t"] * 60 for v in index.values() if "t" in v}
    have.update(t for t, _, _ in ledger["radar"])
    start = int(START.timestamp())
    times = set(range(start, end + 1, 300)) - have
    # Preserve the old sampling scheme. Isolated holes between runs can unlock up to four quartets.
    times.update(
        t + 300
        for t in have
        if t < start
        and t + 300 not in have
        and all(t + x in have for x in (-300, 600, 900))
    )
    for year, month, stop in [(2025, 2, 4), (2026, 2, 3)]:
        a, b = [
            int(datetime(year, m, 1, tzinfo=ZONE).timestamp()) for m in (month, stop)
        ]
        times.update(set(range(a, b, 300)) - have)
    times = [
        ts
        for ts in times
        if datetime.fromtimestamp(ts, ZONE).replace(fold=0).utcoffset()
        == datetime.fromtimestamp(ts, ZONE).replace(fold=1).utcoffset()
    ]
    radar.ROOT = root / "scans"
    radar.ROOT.mkdir(exist_ok=True)
    log = root / "recover.jsonl"
    prior = dict(map(json.loads, log.read_text().splitlines())) if log.exists() else {}
    if any(v["status"] in ("403", "429") for v in prior.values()):
        raise RuntimeError("IMS declined acquisition")
    keys = [radar.key(datetime.fromtimestamp(t, ZONE)) for t in sorted(times)]
    for attempt in range(3):
        todo = [
            k
            for k in keys
            if k not in prior or prior[k]["status"] not in ("ok", "404", "unsupported")
        ]
        if not todo:
            break
        print("Pending", len(todo), flush=True)
        with log.open("a", buffering=1) as out:
            for i in range(0, len(todo), 80):
                for k, v in radar.transfer(todo[i : i + 80]):
                    print(json.dumps([k, v]), file=out)
                    prior[k] = v
                print(i, Counter(v["status"] for v in prior.values()), flush=True)
    if any(prior[k]["status"] not in ("ok", "404", "unsupported") for k in keys):
        raise RuntimeError("Unresolved IMS transfers, inspect recover.jsonl")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    recover(args.root, args.archive)
