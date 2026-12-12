"""Count revised classes on disjoint +15-minute radar/gauge calendars."""
from collections import Counter
from datetime import datetime
from pathlib import Path
import json
import sys

from data import MIN, TZ, load

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "30-transfer"))
import sampling


def summary(items):
    groups = [set() for _ in range(5)]
    counts = Counter()
    for stamp, label in items:
        counts[label] += 1
        groups[label].add(stamp.astimezone(TZ).date())
    return {"targets": len(items), "counts": [counts[i] for i in range(5)],
            "dates_per_class": [len(days) for days in groups]}


def main():
    panels = {}
    selection, _ = load("selection")
    panels["selection"] = [(datetime.fromisoformat(r["target"]), 1 if r["allowed"] == [1, 2] else r["label"])
                           for r in selection if r["horizon"] == 15]
    for name, rows, obs in sampling.load():
        if name == "february":
            continue
        items = []
        for stamp, wet, *_ in rows:
            values = [obs.get(stamp + offset * MIN) for offset in range(-2, 3)]
            if None in values:
                continue
            if wet != int(values[2] > 0):
                raise ValueError("Gauge and radar outcome differ")
            ticks = sum(round(v * 10) for v in values)
            label = 0 if not wet else 1 if ticks == 1 else 2 if ticks == 2 else 3 if ticks <= 6 else 4
            items.append((stamp, label))
        panels[name] = items
    all_items = [x for items in panels.values() for x in items]
    if len(all_items) != len({t for t,_ in all_items}):
        raise ValueError("Duplicate targets")
    result = {key: summary(items) for key, items in panels.items()}
    result["all"] = summary(all_items)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
