"""Validate every replay key, choose using radar only and compare storm blocks."""

import argparse
import csv
import json

import numpy as np
from compare import paired, summarize
from fields import SIZE
from inventory import minute
from radar_run import DIR, OUT, RESULTS, digest, locked_selection, signature
from replay import NAMES, STEPS, index

TARGETS = {15: 5, 30: 8, 60: 14}
CONTROLS = ("still", "combined")
METRICS = (
    "origins",
    "fss",
    "csi",
    "central_csi",
    "core_csi",
    "brier",
    "rank_mae",
    "f1",
    "precision",
    "recall",
    "lattice_csi",
    "wet_brier",
    "clear_brier",
    "fss1",
    "fss5",
    "fss17",
    "area_bias",
)


def dump(path, obj):
    text = json.dumps(obj, indent=2, allow_nan=False) + "\n"
    path.write_text(text)


def choose(rows):
    def key(name):
        return -rows[name]["fss"], rows[name]["brier"], name

    def qualifies(name):
        return all(
            rows[name][m] is not None
            and rows[ref][m] is not None
            and rows[name][m] >= rows[ref][m] - 0.01
            for ref in CONTROLS
            for m in ("central_csi", "core_csi")
        )

    eligible = sorted((k for k in rows if qualifies(k)), key=key)
    choice = eligible[0] if eligible else "combined"
    from transport import NAMES as PURE

    flow, variant = (choice, "pure") if choice in PURE else ("lk", choice)
    return {
        "flow": flow,
        "variant": variant,
        "name": choice,
        "eligible": eligible,
        "maximum": min(rows, key=key),
    }


def freeze(choices, signature, bank):
    path = RESULTS / "freeze.json"
    obj = {
        "leads": choices,
        "split": "selection",
        "signature": signature,
        "bank": bank,
        "selector": digest((DIR / "report.py").read_bytes()),
    }
    if path.exists() and json.loads(path.read_text()) != obj:
        raise ValueError("Existing freeze differs")
    dump(path, obj)


def collect(block):
    parts = json.loads((OUT / "splits.json").read_text())[block]
    keys = list(parts)
    stats = np.empty((len(keys), len(NAMES), len(STEPS), SIZE), np.float64)
    flags = np.empty(stats.shape[:3], bool)
    sign = signature()
    hashes = []
    seen = 0
    for path in sorted((OUT / block).glob("*.npz")):
        with np.load(path) as data:
            end = seen + len(data["keys"])
            if (
                data["keys"].tolist() != keys[seen:end]
                or tuple(data["names"]) != NAMES
                or tuple(data["steps"]) != STEPS
                or data["signature"].item() != sign
            ):
                raise ValueError(f"Unexpected shard or missing rows at {path.name}")
            stats[seen:end] = data["stats"]
            flags[seen:end] = data["flags"] > 0
            hashes.extend(data["hashes"].tolist())
            seen = end
    if seen != len(keys):
        raise ValueError(f"Missing rows, {seen} of {len(keys)}")
    valid = ~np.isnan(stats[:, 0, :, 0])
    times = np.array(list(map(minute, keys)))
    scans = index()
    if not np.array_equal(valid, [[t + 5 * k in scans for k in STEPS] for t in times]):
        raise ValueError("Invalid target eligibility")
    return (
        stats,
        valid,
        flags,
        keys,
        np.array(list(parts.values())),
        times,
        sign,
        digest("".join(hashes).encode()),
    )


def cuts(times, keys, step, valid, flags):
    scans = index()
    start = np.array([scans[t]["area"] for t in times])
    future = np.array(
        [scans[t + 5 * step]["area"] if t + 5 * step in scans else -1 for t in times]
    )
    active = np.array(
        [any(scans[t - 5 * i]["active"] for i in range(4)) for t in times]
    )
    quarter = np.array([(int(k[4:6]) - 1) // 3 for k in keys])
    return dict(
        common=valid[:, [k - 1 for k in TARGETS.values()]].all(axis=1),
        supported=~flags[:, :, step - 1].any(axis=1),
        active=active,
        quiet=~active,
        appearance=(start == 0) & (future > 0),
        growing=future > 2 * start,
        fading=future < 0.5 * start,
        **{f"Q{i + 1}": quarter == i for i in range(4)},
    )


def report(block):
    if block != "selection":
        frozen = locked_selection()
    stats, valid, flags, keys, groups, times, signature, bank = collect(block)
    rows, choices, details = [], {}, {}
    for step in STEPS:
        on = valid[:, step - 1]
        summary = {}
        for j, name in enumerate(NAMES):
            scores = summarize(stats[on, j, step - 1])
            summary[name] = scores
            rows.append(
                dict(
                    minutes=step * 5,
                    method=name,
                    edge=int(flags[on, j, step - 1].sum()),
                    **{k: scores[k] for k in METRICS},
                )
            )
        if step not in TARGETS.values():
            continue
        lead = str(step * 5 - 10)
        decision = choose(summary) if block == "selection" else frozen["leads"][lead]
        choices[lead] = decision
        name = decision["name"]
        print(block, lead, name, "maximum", decision["maximum"], flush=True)
        for n in NAMES:
            print(
                n,
                *[
                    round(summary[n][k], 5) if summary[n][k] is not None else "-"
                    for k in ("fss", "central_csi", "core_csi", "brier")
                ],
            )
        head = list(dict.fromkeys((*CONTROLS, "lk", "rank", decision["maximum"], name)))
        sensitivity = {}
        for k, mask in cuts(times, keys, step, valid, flags).items():
            if (mask & on).any():
                sensitivity[k] = {
                    n: {
                        a: v
                        for a, v in summarize(
                            stats[mask & on, NAMES.index(n), step - 1]
                        ).items()
                        if a in METRICS
                    }
                    for n in head
                }
        comparisons = {}
        for a, b in dict.fromkeys(
            [(name, ref) for ref in CONTROLS]
            + [("rank", "lk"), ("spread", "blur"), (decision["maximum"], "combined")]
        ):
            if a != b:
                comparisons[f"{a}-{b}"] = paired(
                    stats[on, NAMES.index(a), step - 1],
                    stats[on, NAMES.index(b), step - 1],
                    groups[on],
                )
        details[lead] = {
            "scores": summary,
            "comparisons": comparisons,
            "sensitivity": sensitivity,
        }
    with (RESULTS / f"{block}.csv").open("w") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    result = {"signature": signature, "bank": bank, "leads": details}
    dump(OUT / f"{block}.json", result)
    for detail in details.values():
        for n, s in detail["scores"].items():
            del s["lattice"]["points"]
            for cut in s["by_cut"].values():
                for zone in ("central", "ring"):
                    if "reliability" in cut[zone]:
                        del cut[zone]["reliability"]
        for p in detail["comparisons"].values():
            for m in ("fss", "csi", "brier"):
                values = [
                    v for v in p[m].pop("leave_one_out").values() if v is not None
                ]
                p[m]["leave_one_out_range"] = (
                    [min(values), max(values)] if values else None
                )
    dump(RESULTS / f"{block}.json", result)
    if block == "selection":
        freeze(choices, signature, bank)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("block", choices=["selection", "development", "confirmation"])
    report(parser.parse_args().block)
