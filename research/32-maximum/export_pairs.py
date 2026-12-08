"""Export one self-contained row for each usable minute, lead and verifying gauge amount."""
from collections import Counter
import csv
from datetime import datetime, UTC
from functools import lru_cache
import gzip
import json
from pathlib import Path

import numpy as np

from run import HERE, NAMES, TEST, labels, minute, scan_minute


@lru_cache(maxsize=512)
def iso(epoch):
    return datetime.fromtimestamp(epoch*60, UTC).isoformat(timespec="minutes")


def main():
    with gzip.open(HERE/"gauge.csv.gz", "rt") as source:
        readings = [(minute(datetime.fromisoformat(r['target'])),round(float(r['mm'])*10))
                    for r in csv.DictReader(source)]
    stamps, values = np.array(readings).T
    start = int(stamps.min())
    ticks = np.full(int(stamps.max())-start+1,-1,dtype=np.int16)
    ticks[stamps-start] = values
    total = np.convolve(np.maximum(ticks,0), np.ones(5,dtype=int),mode="same")
    truth = labels(ticks)
    tally = Counter()
    dest = HERE/"pairs.csv.gz"
    part = dest.with_suffix(".part")
    with gzip.open(part,"wt",compresslevel=5,newline="") as out, gzip.open(HERE/"radar.csv.gz","rt") as source:
        writer = csv.writer(out)
        writer.writerow(["scan_utc","issue_utc","target_utc","lead_minutes","scan_age_minutes","growth","live",
                         "max5","gauge_mm","centered_five_minute_mm","class","data_split"])
        for r in csv.DictReader(source):
            scan = scan_minute(r['scan'])
            h = int(r['horizon'])
            for age in range(10,15):
                issue = scan+age
                target = issue+h
                idx = target-start
                if not 0 <= idx < len(truth) or truth[idx]<0:
                    continue
                split = "training"
                for panel,(lo,hi) in TEST.items():
                    if scan-15>=lo and target+2<hi:
                        split=panel
                        break
                    if scan-15<hi and target+2>=lo:
                        split="boundary"
                        break
                writer.writerow([iso(scan),iso(issue),iso(target),h,age,r["growth"],r["live"],r["max5"],
                                 ticks[idx]/10,total[idx]/10,NAMES[truth[idx]],split])
                tally[h,split]+=1
    fits=json.loads((HERE/"coverage.json").read_bytes())
    for h,v in fits.items():
        if tally[int(h),"training"]!=v["final"]["targets"]:
            raise ValueError(f"Pair count differs from fitted training roster at {h}")
    part.replace(dest)
    print("Exported",sum(tally.values()),"verified rows",flush=True)


if __name__=="__main__":
    main()
