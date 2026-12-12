"""Join private forecast target points to eyewitness labels. Times are UTC epoch milliseconds."""
import argparse
from bisect import bisect_right
import json
import sys
import time

from geometry import radar_cell
from eyewitness import export_rows


def match(intervals, targets):
    rows = list(intervals)
    starts = [row["valid_from"] for row in rows]
    for target in targets:
        target_at = target["target_at"]
        if type(target_at) is not int:
            raise ValueError("target_at must be epoch milliseconds")
        position = bisect_right(starts, target_at) - 1
        if position < 0:
            continue
        row = rows[position]
        cell = radar_cell(target["latitude"], target["longitude"])
        if (target_at < row["valid_until"] and cell is not None
                and cell == radar_cell(row["latitude"], row["longitude"])):
            yield dict(target, observation_id=row["id"], source=row["source"],
                       condition=row["condition"], observation_age_ms=target_at-row["observed_at"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", required=True)
    args = parser.parse_args()
    spans = export_rows(args.db, "intervals", int(time.time() * 1000))
    for record in match(spans, (json.loads(line) for line in sys.stdin)):
        print(json.dumps(record, allow_nan=False))
