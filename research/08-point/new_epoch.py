"""Build a held-out point-time panel using disjoint local calendar dates."""

import csv
import gzip
import hashlib
import json
import subprocess
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "07-point"))
from predictors import FMT, X, Y, features, input_stamps, radar_image
from observations import load_minutes
import round2_collect as radar

CACHE = HERE / "cache/epoch"
GAUGE = CACHE / "gauge"
RADAR = CACHE / "radar"
DATES = {
    "march_2025": ("2025-03-01", "2025-03-29"),
    "spring_2026": ("2026-04-13", "2026-05-11"),
}
TZ = ZoneInfo("Asia/Jerusalem")
STANDARD = timezone(timedelta(hours=2))
MIN = timedelta(minutes=1)


def bounds(split):
    return tuple(
        datetime.fromisoformat(s).replace(tzinfo=TZ).astimezone(UTC)
        for s in DATES[split]
    )


def fetch_gauge(task):
    left, right = task
    key = f"{left:{FMT}}-{right:{FMT}}"
    path = GAUGE / ("minute-" + key + ".json.gz")
    if not path.exists():
        url = (
            "https://ims.gov.il/en/envista_station_data_time_range/299/Rain_1_min/"
            + key.replace("-", "/")
            + "/1/W/C/M/W"
        )
        body = subprocess.check_output(
            [
                "curl",
                "-fsSL",
                "--compressed",
                "--connect-timeout",
                "8",
                "--max-time",
                "45",
                "--retry",
                "3",
                url,
            ]
        )
        rows = json.loads(body)["data"]["records"]
        if not rows or any(r["sid"] != "299" for r in rows):
            raise ValueError(f"Invalid gauge data for {key}")
        temp = path.with_suffix(".part")
        temp.write_bytes(gzip.compress(body))
        temp.replace(path)


def make_design():
    tasks = []
    for split in DATES:
        left, end = [v.astimezone(STANDARD) for v in bounds(split)]
        while left < end:
            right = min(end, left + timedelta(days=7))
            tasks.append((left, right))
            left = right
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(fetch_gauge, tasks))
    observations = load_minutes(cache=GAUGE)
    design = {}
    counts = {}
    for split in DATES:
        start, end = bounds(split)
        t = start + 15 * MIN
        rows = {}
        count = Counter()
        while t + 25 * MIN < end:
            stamp = t.astimezone(TZ).strftime(FMT)
            frames = input_stamps(stamp)
            actual = tuple(
                (t - i * MIN).astimezone(TZ).strftime(FMT) for i in (15, 10, 5, 0)
            )
            observation = observations.get(t + 25 * MIN)
            if actual != frames:
                count["dst_excluded"] += 1
            elif observation is None:
                count["missing_gauge"] += 1
            else:
                y = int(observation > 0)
                count["eligible_wet" if y else "eligible_dry"] += 1
                digest = hashlib.sha256(("point-epoch-08/" + stamp).encode()).digest()
                if y or int.from_bytes(digest, "big") * 30 < 2**256:
                    rows[stamp] = y
                    count["sample_wet" if y else "sample_dry"] += 1
            t += 5 * MIN
        counts[split] = count
        design[split] = rows
    (CACHE / "design.json").write_text(json.dumps(design))
    print("FROZEN", counts, flush=True)
    return design, counts


def download(design):
    radar.ROOT = RADAR
    log = CACHE / "transfers.jsonl"
    memo = (
        dict(json.loads(l) for l in log.read_text().splitlines())
        if log.exists()
        else {}
    )
    origins = sorted(t for rows in design.values() for t in rows)
    needed = {f for t in origins for f in input_stamps(t)}
    for p in HERE.parents[1].rglob("????????????.png"):
        if p.parent != RADAR and p.stem in needed and p.is_file():
            dest = RADAR / p.name
            if not dest.exists():
                dest.symlink_to(p.resolve())
    with log.open("a", buffering=1) as stream:
        for attempt in range(3):
            viable = [
                t
                for t in origins
                if not any(
                    memo.get(k, {}).get("status") in ("unsupported", "404")
                    for k in input_stamps(t)
                )
            ]
            pending = sorted(
                {
                    k
                    for t in viable
                    for k in input_stamps(t)
                    if memo.get(k, {}).get("status") != "ok"
                }
            )
            for i in range(0, len(pending), 100):
                for key, value in radar.transfer(pending[i : i + 100]):
                    print(json.dumps([key, value]), file=stream)
                    memo[key] = value
                print(
                    "completed",
                    attempt,
                    i + len(pending[i : i + 100]),
                    "of",
                    len(pending),
                    flush=True,
                )
    return memo


def make_features(stamp):
    cv2.setNumThreads(1)
    frames = [radar_image(RADAR / (k + ".png")) for k in input_stamps(stamp)]
    if any(x is None for x in frames):
        raise ValueError(stamp)
    if not any(np.any(m) for m, _ in frames):
        return [0.0] * 5
    f = features(frames, (4, 5))
    p = f["combined"][1]
    return [
        float(v)
        for v in (
            f["live"][1, Y, X],
            p[Y, X],
            p[Y - 1 : Y + 2, X - 1 : X + 2].mean(),
            p[Y - 2 : Y + 3, X - 2 : X + 3].max(),
            f["combined"][0, Y, X],
        )
    ]


def audit_gauge(observations):
    """Check reported minute increments against independent ten-minute archive totals."""
    report = {}
    for split in DATES:
        start, end = bounds(split)
        summary = Counter()
        known = {}
        a = start.astimezone(STANDARD)
        b = end.astimezone(STANDARD)
        while a < b:
            stop = min(b, a + timedelta(days=7))
            tag = f"{a:{FMT}}-{stop:{FMT}}"
            path = CACHE / ("ten-minute-" + tag + ".json.gz")
            if not path.exists():
                url = (
                    "https://ims.gov.il/en/envista_station_all_data_time_range/178/Rain/"
                    + tag.replace("-", "/")
                    + "/1/W/C/M/W"
                )
                data = subprocess.check_output(
                    [
                        "curl",
                        "-fsSL",
                        "--compressed",
                        "--connect-timeout",
                        "8",
                        "--max-time",
                        "45",
                        "--retry",
                        "3",
                        url,
                    ]
                )
                rows = json.loads(data)["data"]["records"]
                if not rows or any(row["sid"] != "178" for row in rows):
                    raise ValueError(tag)
                tmp = path.with_suffix(".part")
                tmp.write_bytes(gzip.compress(data))
                tmp.replace(path)
            with gzip.open(path, "rt") as f:
                rows = json.load(f)["data"]["records"]
            for row in rows:
                when = (
                    datetime.strptime(row["date_for_sort"], FMT)
                    .replace(tzinfo=STANDARD)
                    .astimezone(UTC)
                )
                if when in known and row["Rain"] != known[when]:
                    raise ValueError(when)
                known[when] = row["Rain"]
            a = stop
        t = start + 10 * MIN
        while t <= end:
            ten = known.get(t)
            minute = [observations.get(t - i * MIN) for i in range(10)]
            if ten in ("-", None) or None in minute:
                summary["missing"] += 1
            else:
                summary["checked"] += 1
                summary["matched"] += abs(sum(minute) - float(ten)) < 1e-6
                summary["wet_ten_minute"] += float(ten) > 0
            t += 10 * MIN
        report[split] = summary
    return report


def main():
    for d in (GAUGE, RADAR):
        d.mkdir(parents=True, exist_ok=True)
    design, counts = make_design()
    memo = download(design)
    observations = load_minutes(cache=GAUGE)
    path = HERE / "new-epoch.csv.gz"
    temp = CACHE / "panel.part"
    with gzip.open(temp, "wt") as out, ProcessPoolExecutor(4) as pool:
        writer = csv.writer(out)
        writer.writerow(
            [
                "split",
                "sampling",
                "scan",
                "horizon",
                "y",
                "w",
                "live",
                "growth",
                "spatial",
                "max5",
                "lag5",
                "tip30",
                "tip120",
            ]
        )
        for split, rows in design.items():
            keep = [
                t
                for t in rows
                if all(memo.get(k, {}).get("status") == "ok" for k in input_stamps(t))
            ]
            wet_days = set()
            for t, v in zip(
                keep, pool.map(make_features, keep, chunksize=6), strict=True
            ):
                y = rows[t]
                w = 1 if y else 30
                instant = datetime.strptime(t, FMT).replace(tzinfo=TZ).astimezone(UTC)
                prior = [observations.get(instant - n * MIN) for n in range(30, 150)]
                tips = [
                    sum(v > 0 for v in prior[:length]) / length
                    if None not in prior[:length]
                    else ""
                    for length in (30, 120)
                ]
                writer.writerow([split, "point_stratified", t, 15, y, w, *v, *tips])
                counts[split]["supported_wet" if y else "supported_dry"] += 1
                if y:
                    wet_days.add(
                        (datetime.strptime(t, FMT) + 25 * MIN).date().isoformat()
                    )
            counts[split]["wet_dates"] = sorted(wet_days)
    temp.replace(path)
    summary = {
        "periods": DATES,
        "gauge_crosscheck": audit_gauge(observations),
        "counts": counts,
        "csv_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "protocol_sha256": hashlib.sha256(
            (CACHE / "protocol.md").read_bytes()
        ).hexdigest(),
        "transfer_status": Counter(v["status"] for v in memo.values()),
    }
    (HERE / "new-epoch-summary.json").write_text(json.dumps(summary, indent=2))
    print(summary, flush=True)


if __name__ == "__main__":
    main()
