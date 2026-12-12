# Reproduce the evaluation

From the repository root, restore the research script with the command below, then follow the command in the findings. The script is included verbatim for audit.

~~~sh
sed -n '/^```python$/,/^```$/p' research/53-input-freshness/REPLAY.md | sed '1d;$d' > research/53-input-freshness/census.py
~~~

```python
"""Count complete forecast inputs that actually arrived by each issue time."""

import argparse
import hashlib
import json
import sqlite3
from collections import defaultdict
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path


def census(rows, cutoff):
    first = defaultdict(dict)
    outcomes = {}
    digest = hashlib.sha256()
    for source, observed, received, value in rows:
        digest.update(json.dumps([source, observed, received, value]).encode() + b"\n")
        first[source][observed] = min(received, first[source].get(observed, received))
        if source == "coast_minute":
            rain = json.loads(value)
            if rain < 0:
                raise ValueError("Negative gauge increment")
            outcomes[observed] = rain > 0

    def complete(source, stamps, issue):
        return all(t in first[source] and first[source][t] <= issue for t in stamps)

    start = min(min(stamps.values()) for stamps in first.values())
    slots = range(((start + 299) // 300) * 300, cutoff + 1, 300)
    counts = defaultdict(int)
    verified = {h: {"wet": 0, "dry": 0, "missing_or_future": 0} for h in (15, 30, 60)}
    for issue in slots:
        for name, source, offsets in (
            ("baseline_radar", "radar", (25, 20, 15, 10)),
            ("newer_radar", "radar", (20, 15, 10, 5)),
            ("newer_radar_frame", "radar", (5,)),
            ("baseline_gauge_block", "coast_minute", range(20, 30)),
            ("newer_gauge_block", "coast_minute", range(10, 20)),
        ):
            counts[name] += complete(source, (issue - 60 * m for m in offsets), issue)
        counts["any_gauge_newer_than_20min"] += any(
            complete("coast_minute", (issue - 60 * m,), issue) for m in range(20)
        )
        for h, group in verified.items():
            window = range(issue + (h - 4) * 60, issue + (h + 6) * 60, 60)
            if window[-1] > cutoff or any(m not in outcomes for m in window):
                group["missing_or_future"] += 1
            else:
                group["wet" if any(outcomes[m] for m in window) else "dry"] += 1

    return {
        "as_of_utc": datetime.fromtimestamp(cutoff, timezone.utc).isoformat(),
        "first_slot_utc": datetime.fromtimestamp(slots.start, timezone.utc).isoformat(),
        "slots": len(slots),
        "first_receipt_minimum_lag_seconds": {
            source: min(r - t for t, r in stamps.items()) for source, stamps in first.items()
        },
        "eligible_slots": dict(counts),
        "verified_as_of_snapshot": verified,
        "input_sha256": digest.hexdigest(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("cutoff", type=int, help="Snapshot cutoff in Unix seconds")
    args = parser.parse_args()
    with closing(sqlite3.connect(args.database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        rows = db.execute(
            "SELECT source,observed,received,value FROM revision WHERE received <= ? AND "
            "((source='coast_minute' AND key='299') OR (source='radar' AND key='ims')) "
            "ORDER BY id", (args.cutoff,)
        )
        print(json.dumps(census(rows, args.cutoff), indent=2))
```
