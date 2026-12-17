"""Block active echoes until six continuously observed clear hours."""

import json
from collections import Counter

from inventory import BLOCKS, minute
from radar_run import OUT, RESULTS, ROOT, digest


def events(index, gap=None):
    last = None
    run = 0
    start = None
    result = {}
    for t in sorted(index):
        if last is not None and gap is not None and t - last >= gap:
            start = None
        if last != t - 5:
            run = 0
        if index[t]["active"]:
            if start is None:
                start = t
            result[start] = t
            run = 0
        else:
            run += 1
            if run >= 72:
                start = None
        last = t
    return result


def split(data, gap=None, *, blocks=BLOCKS):
    index = {r["t"]: dict(r, key=k) for k, r in data.items() if "error" not in r}
    storms = events(index, gap)
    splits, report = {}, {}
    for block, (begin, end) in blocks.items():
        lo, hi = [minute(k + "0000") for k in (begin, end)]
        times = [t for t in sorted(index) if lo <= t < hi]
        keys = [
            t
            for t in times
            if t >= lo + 15 and t + 70 < hi and all(t - i in index for i in (5, 10, 15))
        ]
        groups = {}
        for a, b in storms.items():
            if b < lo or a >= hi:
                continue
            group = "storm" + index[a]["key"] if a >= lo and b < hi else None
            for t in range(max(lo, a - 70), min(hi, b + 20), 5):
                if t in groups:
                    raise ValueError("Overlapping storms")
                groups[t] = group
        kept = {
            t: groups.get(t, "day" + index[t]["key"][:8])
            for t in keys
            if groups.get(t, True) is not None
        }
        result = splits[block] = {index[t]["key"]: g for t, g in kept.items()}
        targets = [sum(t + i * 5 in index for t in kept) for i in range(1, 15)]
        report[block] = {
            "scheduled": (hi - lo) // 5,
            "decoded": len(times),
            "quartets": len(keys),
            "purged": len(keys) - len(kept),
            "eligible": len(result),
            "groups": len(set(result.values())),
            "storms": len({g for g in result.values() if g.startswith("storm")}),
            "targets": targets,
            "common": sum(all(t + i * 5 in index for i in (5, 8, 14)) for t in kept),
            "continuous": sum(
                all(t + i * 5 in index for i in range(1, 15)) for t in kept
            ),
            "digest": digest(json.dumps(result, sort_keys=True).encode()),
        }
    return splits, report


if __name__ == "__main__":
    data = json.loads((OUT / "index.json").read_text())
    splits, report = split(data)
    (OUT / "splits.json").write_text(json.dumps(splits))
    report["source"] = {
        "scans": len(data),
        "errors": Counter(r["error"] for r in data.values() if "error" in r),
        "decoder": digest((ROOT / "research/models.py").read_bytes()),
        "index": digest((OUT / "index.json").read_bytes()),
    }
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "inventory.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)
