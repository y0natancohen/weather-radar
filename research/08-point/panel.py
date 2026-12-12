"""Build paired minute-gauge transfer panels without consulting any forecast errors."""

import csv
import gzip
import hashlib
import json
import sys
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent / "07-point"
FUSION = HERE.parent / "06-fusion"
sys.path.insert(0, str(PRIOR))
from observations import load_minutes

LOCAL = ZoneInfo("Asia/Jerusalem")
FMT = "%Y%m%d%H%M"
MINUTE = timedelta(minutes=1)
HORIZONS = (5, 10, 15, 30, 60)
COLUMNS = (
    "live",
    "growth",
    "spatial",
    "max5",
    "lag5",
    "lag5_spatial",
    "sequence",
    "fusion",
)
SPECS = {
    "spring": (
        "2026-03-16",
        "2026-04-13",
        "confirm",
        "enriched-design.json",
        "enriched-manifest.json",
    ),
    "autumn": (
        "2026-10-12",
        "2026-11-23",
        "prospective-season",
        "onset/design.json",
        "onset/manifest.json",
    ),
}


def read(path):
    return json.loads(path.read_text())


def clock(stamp):
    return datetime.strptime(stamp, FMT).replace(tzinfo=LOCAL)


def straightforward(inputs):
    local = [clock(s) for s in inputs]
    return all(
        t.replace(fold=0).utcoffset() == t.replace(fold=1).utcoffset() for t in local
    ) and all(
        b.astimezone(timezone.utc) - a.astimezone(timezone.utc) == 5 * MINUTE
        for a, b in zip(local, local[1:])
    )


def build():
    feature_file = PRIOR / "features.csv.gz"
    features = {}
    with gzip.open(feature_file, "rt") as source:
        for row in csv.DictReader(source):
            key = row["scan"], int(row["scan_lead"])
            if key in features:
                raise ValueError(f"Duplicate predictor {key}")
            features[key] = {name: row[name] for name in COLUMNS}
    gauge = load_minutes()
    summaries = {}
    fingerprints = [feature_file, HERE / "cache/panel-registration.md"]
    fields = [
        "split",
        "sampling",
        "scan",
        "age",
        "horizon",
        "scan_lead",
        "target_utc",
        "y",
        "w",
        *COLUMNS,
    ]
    with gzip.open(HERE / "panel.csv.gz", "wt", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        for split, (start, stop, regular, design, manifest) in SPECS.items():
            lower, upper = (
                datetime.fromisoformat(d).replace(tzinfo=LOCAL) for d in (start, stop)
            )
            paths = [
                FUSION / regular / "manifest.json",
                FUSION / "surface" / design,
                FUSION / "surface" / manifest,
            ]
            fingerprints.extend(paths)
            calendar, enrichment, source = map(read, paths)
            enriched_usable = set(source["usable"])
            for sampling in ("calendar", "enriched"):
                summary = {"origins": Counter(), "leads": {}}
                summary["leads"] = {str(h): Counter() for h in HORIZONS}
                positives = {h: set() for h in HORIZONS}
                summaries[f"{split}/{sampling}"] = summary
                origins = (calendar if sampling == "calendar" else enrichment)[
                    "origins"
                ]
                for stamp, item in origins.items():
                    t = clock(stamp)
                    if not lower <= t < upper:
                        continue
                    counts = summary["origins"]
                    counts["scheduled"] += 1
                    utc = t.astimezone(timezone.utc)
                    if sampling == "calendar":
                        inputs = item[:4]
                        weight = 1
                    else:
                        inputs = item["inputs"]
                        weight = 1 if item["gauge_mm"] > 0 else 30
                        counts[
                            "sampled_wet_stratum"
                            if weight == 1
                            else "sampled_dry_stratum"
                        ] += 1
                        if stamp not in enriched_usable:
                            counts["unsupported_input"] += 1
                            continue
                        total = sum(gauge[utc + d * MINUTE] for d in range(11, 16))
                        if abs(total - item["gauge_mm"]) > 1e-6:
                            raise ValueError(f"Stratum gauge mismatch at {stamp}")
                    if len(inputs) != 4 or inputs[-1] != stamp:
                        raise ValueError(f"Noncausal frame list {stamp}")
                    if not straightforward(inputs):
                        counts["clock_excluded"] += 1
                        continue
                    if (stamp, 25) not in features:
                        counts["unsupported_input"] += 1
                        continue
                    counts["supported"] += 1
                    if sampling == "enriched":
                        counts[
                            "supported_wet_stratum"
                            if weight == 1
                            else "supported_dry_stratum"
                        ] += 1
                    for h in HORIZONS:
                        lead = h + 10
                        target = utc + lead * MINUTE
                        lead_counts = summary["leads"][str(h)]
                        if target >= upper.astimezone(timezone.utc):
                            lead_counts["outside_period"] += 1
                            continue
                        if target not in gauge:
                            lead_counts["unknown_label"] += 1
                            continue
                        y = int(gauge[target] > 0)
                        if y:
                            positives[h].add(target.astimezone(LOCAL).date())
                        lead_counts["scored"] += 1
                        lead_counts["wet"] += y
                        lead_counts["weighted_wet"] += weight * y
                        lead_counts["sum_weights"] += weight
                        writer.writerow(
                            dict(
                                split=split,
                                sampling=sampling,
                                scan=stamp,
                                age=10,
                                horizon=h,
                                scan_lead=lead,
                                target_utc=target.isoformat(),
                                y=y,
                                w=weight,
                                **features[stamp, lead],
                            )
                        )
                for h in HORIZONS:
                    summary["leads"][str(h)]["wet_dates"] = len(positives[h])
    summary = {
        "panels": summaries,
        "sha256": {
            str(p.relative_to(HERE.parent)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in fingerprints + [HERE / "panel.csv.gz"]
        },
    }
    (HERE / "panel-summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    print({k: (x["origins"], x["leads"]["15"]) for k, x in summaries.items()})


if __name__ == "__main__":
    build()
