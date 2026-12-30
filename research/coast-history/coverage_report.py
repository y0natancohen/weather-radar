"""Report the original and expanded schedules without assigning any new split."""

import argparse
import csv
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from history import ANCHORS, START, checksum, rate_labels
from plotly.offline import get_plotlyjs


def stamp(t):
    return datetime.fromtimestamp(int(t), UTC).strftime("%Y-%m-%d %H:%M")


def scope(d):
    issue = d["issue"]
    regional = np.zeros(len(issue), bool)
    regional[d["regional_index"]] = True
    coast = np.zeros_like(regional)
    coast[d["coast_index"]] = ~d["coast_test"]
    frozen, later = [d["matched_split"] == i for i in (1, 2)]
    union = regional | coast | frozen | later
    cut = issue[later].max()
    complete = (d["y"] >= 0).all(1)
    week = issue > d["scan_time"][-1] + 600 - 7 * 86400
    result = {
        "Regional archive": regional,
        "Coast v2 train": coast,
        "Frozen": frozen,
        "Later": later,
        "Both evaluations": frozen | later,
        "Before · unique": union,
        "Added · unique": ~union,
        "Between panels": (issue > issue[frozen].max()) & (issue < issue[later].min()),
        "After Later": issue > cut,
        "Last 7 days": week,
        "After · unique": np.ones_like(regional),
        "After · complete": complete,
        "After Later · on time": (issue > cut) & (d["timing"] == "on_time") & complete,
        "Last 7 days · on time": week & (d["timing"] == "on_time") & complete,
    }
    for partition in ("train", "validation", "test"):
        member = np.zeros_like(regional)
        member[d["regional_index"]] = d["regional_" + partition].any(1)
        result["Regional · " + partition] = member
    return result


def stats(d, mask):
    issue, y = d["issue"][mask], d["y"][mask]
    group = d["storm"][mask]
    times = issue[:, None] + ANCHORS[1:] * 60
    heavy = y[:, 1:] >= 3
    burst = d["burst"][mask]
    complete = (y >= 0).all(1)
    return {
        "first": stamp(issue[0]),
        "last": stamp(issue[-1]),
        "issues": len(issue),
        "complete": int(complete.sum()),
        "full65": int((d["ticks"][mask] >= 0).all(1).sum()),
        "missing": int((y < 0).sum()),
        "classes": np.bincount(y[y >= 0], minlength=5).tolist(),
        "storms": len(np.unique(group[group > 0])),
        "heavy": int(heavy.sum()),
        "heavy_targets": len(np.unique(times[heavy])),
        "bursts": int(burst.sum()),
        "burst_targets": len(np.unique(times[burst])),
        "burst_heavy": int((burst & heavy).sum()),
        "lead_classes": [
            np.bincount(col[col >= 0], minlength=5).tolist() for col in y.T
        ],
        "timing": {
            k: int((d["timing"][mask] == k).sum())
            for k in ("archive", "late", "on_time")
        },
    }


def runs(kind, stamps, step):
    for a in np.split(stamps, np.flatnonzero(np.diff(stamps) != step) + 1):
        if len(a):
            yield [kind, stamp(a[0]), stamp(a[-1]), len(a)]


def coverage(d, masks, out):
    times = d["issue"]
    minute = int(d["gauge_start"]) + np.arange(len(d["gauge_tick"])) * 60
    ok = d["gauge_tick"] >= 0
    end = minute[-1]
    scans = d["scan_time"]
    slots = np.arange(START, scans[-1] + 601, 300)
    pos = np.searchsorted(times, slots).clip(max=len(times) - 1)
    quartet = times[pos] == slots
    timing = d["timing"][pos]
    labels = (d["y"][pos] >= 0).all(1)
    original = masks["Before · unique"][pos] & quartet
    complete = quartet & labels
    on = (timing == "on_time") & quartet
    recent = np.arange(START, scans[-1] + 1, 300)
    gauge_missing = minute[~ok]
    missing = recent[~np.isin(recent, scans)]
    old_slots = np.arange(scans[0], START, 300)
    history_absent = old_slots[~np.isin(old_slots, scans)]
    with (out / "gaps.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["series", "first_utc", "last_utc", "count"])
        for name, stamps, step in [
            ("gauge", gauge_missing, 60),
            ("historical_scan_absent", history_absent, 300),
            ("scan", missing, 300),
            ("quartet", slots[~quartet], 300),
            ("late", slots[quartet & (timing == "late")], 300),
            ("label", slots[quartet & ~labels], 300),
        ]:
            writer.writerows(runs(name, stamps, step))
    frozen = times[masks["Frozen"]]
    later = times[masks["Later"]]
    windows = {
        "Recent": (slots[0], slots[-1]),
        "Between panels": (frozen[-1] + 300, later[0] - 300),
        "After Later": (later[-1] + 300, slots[-1]),
        "Last 7 days": (slots[-1] - 7 * 86400 + 300, slots[-1]),
    }
    audit = {}
    for name, (lo, hi) in windows.items():
        sel = (slots >= lo) & (slots <= hi)
        audit[name] = {
            "first": stamp(lo),
            "last": stamp(hi),
            "slots": int(sel.sum()),
            "before": int(original[sel].sum()),
            "quartets": int(quartet[sel].sum()),
            "complete": int(complete[sel].sum()),
            "no_quartet": int((~quartet[sel]).sum()),
            "missing_labels": int((quartet & ~labels)[sel].sum()),
            "on_time_complete": int((on & complete)[sel].sum()),
            "late": int((quartet & (timing == "late"))[sel].sum()),
            "archive": int((quartet & (timing == "archive"))[sel].sum()),
        }
    audit["raw"] = {
        "first": stamp(minute[0]),
        "last": stamp(end),
        "gauge": int(ok.sum()),
        "original_gauge": int(((d["gauge_origin"] & 1) > 0).sum()),
        "wet": int((d["gauge_tick"] > 0).sum()),
        "recent_gauge": int(ok[minute >= START].sum()),
        "recent_missing": int((gauge_missing >= START).sum()),
        "radar": len(scans),
        "transfers": {
            period: {
                status: int(((d["attempt_status"] == status) & sel).sum())
                for status in ("ok", "404", "unsupported")
            }
            for period, sel in [
                ("historical", d["attempt_time"] < START),
                ("recent", d["attempt_time"] >= START),
            ]
        },
        "first_scan": stamp(scans[0]),
        "last_scan": stamp(scans[-1]),
        "recent_scans": len(recent) - len(missing),
        "recent_missing_scan": len(missing),
        "origins": {
            str(k): int((d["scan_origin"] == k).sum())
            for k in np.unique(d["scan_origin"])
        },
        "latest_complete": stamp(times[(d["y"] >= 0).all(1)][-1]),
        "latest_on_time": stamp(slots[on & complete][-1]),
    }
    center = (slots - int(d["gauge_start"])) // 60
    mm = np.where(ok, d["gauge_tick"] / 10, np.nan)
    rain = rate_labels(mm, center)
    before = np.where(original, 1, 0)
    before[quartet & (d["matched_split"][pos] == 1)] = 2
    before[quartet & (d["matched_split"][pos] == 2)] = 3
    radar = np.select([on, quartet & (timing == "late"), quartet], [1, 2, 3], default=0)
    after = np.select(
        [~quartet, ~labels, on, timing == "late"], [0, 1, 2, 3], default=4
    )
    all_days = np.arange(minute[0] // 86400, slots[-1] // 86400 + 1)

    def daily(stamps):
        return np.bincount(
            stamps // 86400 - all_days[0], minlength=len(all_days)
        ).tolist()

    detail = {
        "start": int(slots[0]),
        "end": int(slots[-1]),
        "windows": {k: list(map(int, v)) for k, v in windows.items()},
        "z": [
            before.tolist(),
            (1 + rain).tolist(),
            np.select(
                [
                    np.isin(slots, scans),
                    slots > scans[-1],
                    np.isin(
                        slots, d["attempt_time"][d["attempt_status"] == "unsupported"]
                    ),
                ],
                [1, 2, 3],
                default=0,
            ).tolist(),
            radar.tolist(),
            after.tolist(),
        ],
        "days": int(all_days[0] * 86400),
        "daily": [
            daily(minute[ok]),
            daily(scans),
            daily(times[masks["Before · unique"]]),
            daily(times[(d["y"] >= 0).all(1)]),
        ],
    }
    return audit, detail


def table(stats):
    lines = [
        "| Cohort | First UTC | Last UTC | Issues | All four | Storms | Dry | Light | Moderate | Heavy | Violent | Heavy+ pairs / times | Burst pairs / times |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k, r in stats.items():
        fields = [
            k,
            r["first"],
            r["last"],
            r["issues"],
            r["complete"],
            r["storms"],
            *r["classes"],
            f"{r['heavy']} / {r['heavy_targets']}",
            f"{r['bursts']} / {r['burst_targets']}",
        ]
        lines.append("| " + " | ".join(map(str, fields)) + " |")
    return "\n".join(lines)


def main(path, out):
    out.mkdir(parents=True, exist_ok=True)
    with np.load(path) as f:
        d = {k: f[k] for k in f.files if k not in ("scan_png", "scan_sha256", "x")}
    masks = scope(d)
    results = {k: stats(d, s) for k, s in masks.items()}
    audit, detail = coverage(d, masks, out)
    summary = {"sha256": checksum(path), "cohorts": results, "calendar": audit}
    (out / "coverage.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out / "counts.md").write_text(table(results) + "\n")
    template = Path(__file__).with_name("timeline.html").read_text()
    html = template.replace("/*PLOTLY*/", get_plotlyjs()).replace(
        "/*DATA*/", json.dumps(dict(**detail, **summary))
    )
    (out / "timeline.html").write_text(html)
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="Verified Coast history NPZ")
    parser.add_argument(
        "out", type=Path, help="Directory for the local timeline and coverage reports"
    )
    args = parser.parse_args()
    main(args.path, args.out)
