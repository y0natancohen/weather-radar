"""Build the local retrospective Coast comparison from the full-input coverage audit."""

import argparse
import csv
import gzip
import io
import json
import shutil
import subprocess
import tempfile
from collections import Counter
from functools import cache
from pathlib import Path

from score import DEFAULT_DATA, checksum
from sensor_archive import (
    LEADS,
    OFFSETS,
    Archive,
    challenger,
    csv_rows,
    incumbent,
    iso,
    minute,
    replay,
    scan_issue,
    scan_stamp,
)

VERSION = "v1-preview"
CUTOFF = minute("2026-04-01")
RESUME = minute("2026-04-02")
END = minute("2026-12-09")


def split_for(t):
    if t + 65 < CUTOFF:
        return "train"
    if t >= RESUME and t - 30 * 60 >= CUTOFF and t + 65 < END:
        return "eval"
    return None


def clock(t, raw):
    names = [scan_stamp(t - age) + ".png" for age in OFFSETS]
    if all((raw / ".radar-week" / n).is_file() for n in names):
        return "five_minute_collection"
    if (t - 10) % 60 == 0 and all(
        (raw / "research/07-point/cache/calendar" / n).is_file() for n in names
    ):
        return "hourly_calendar"
    return None


def encode(obj):
    return (
        json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode()


def write_rows(path, columns, rows):
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(columns)
    writer.writerows(rows)
    path.write_bytes(gzip.compress(stream.getvalue().encode(), mtime=0))


def target_label(readings, t, h):
    values = [readings[t + h + k] for k in range(-4, 6)]
    return int(any(v > 0 for v in values))


def wet_episodes(readings):
    # Phase 33 splits episodes at six dry hours or a gap in the gauge record.
    events = {}
    last_minute = last_wet = event = None
    for m, amount in sorted(readings.items()):
        if last_minute is None or m != last_minute + 1:
            last_wet = None
        if amount > 0:
            if last_wet is None or m - last_wet > 360:
                event = m
            events[m] = event
            last_wet = m
        last_minute = m
    return events


def calendar_stats(times, readings, episodes):
    days = sorted({t // 1440 for t in times})
    weather, seasons = Counter(), Counter()
    for day in days:
        vv = [readings.get(day * 1440 + k) for k in range(1440)]
        weather[
            "rainy"
            if any(v is not None and v > 0 for v in vv)
            else "confirmed_dry"
            if None not in vv
            else "unknown"
        ] += 1
        month = int(iso(day * 1440)[5:7])
        seasons[("winter", "spring", "summer", "autumn")[month % 12 // 3]] += 1
    windows = [(t + h - 4, t + h + 5) for t in times for h in LEADS]
    observed_storms = {
        episodes[m] for lo, hi in windows for m in range(lo, hi + 1) if m in episodes
    }
    wet_windows = sum(
        any(m in episodes for m in range(lo, hi + 1)) for lo, hi in windows
    )
    months = Counter(iso(d * 1440)[:7] for d in days)
    return {
        "issues": len(times),
        "rows": len(windows),
        "dates": len(days),
        "seasons": dict(seasons),
        "weather": dict(weather),
        "monthly_dates": dict(months),
        "wet_windows": wet_windows,
        "wet_fraction": wet_windows / len(windows),
        "observed_storms": len(observed_storms),
    }


def dry_break(readings, first, last):
    length = 0
    for m in range(first, last):
        length = length + 1 if readings.get(m) == 0 else 0
        if length == 1440:
            return [iso(m - 1439), iso(m)]
    raise ValueError("No complete dry day separates the train and eval weather systems")


def build(args, out):
    coverage = args.coverage
    historical = coverage / "full-input-forecast-index.csv"
    times = {}
    excluded = Counter()
    for r in csv_rows(historical):
        t = minute(r["issue_utc"])
        if t in times:
            raise ValueError(f"Duplicate input time {iso(t)}")
        split = split_for(t)
        schedule = clock(t, args.raw) if split == "eval" else "historical"
        if split is None or schedule is None:
            excluded[
                "boundary" if split is None else "no_independent_collection_record"
            ] += 1
            continue
        times[t] = (r, split, schedule)
    folders = list((coverage / "recovered").glob("*/coverage.json"))
    regular = []
    for p in sorted((coverage / "regular-2026/recovered").glob("*/coverage.json")):
        states = json.loads(p.read_text())
        if not (
            states["radar"] == 4
            and states["infrared"] == 2
            and states["metar"] is True
            and states["station_histories_and_surface"] is True
            and states["all_verification_minutes"]
        ):
            excluded["incomplete_clock_sample"] += 1
            continue
        t = scan_issue(p.parent)
        if split_for(t) != "eval":
            excluded["boundary"] += 1
            continue
        regular.append(t)
        folders.append(p)
    archive = Archive(
        coverage,
        args.raw,
        args.cache,
        args.station_cache,
        set(times) | set(regular),
        [p.parent for p in folders],
    )
    for t in regular:
        try:
            archive.sounding(t)
            archive.airport(t, "regular")
        except ValueError as exc:
            excluded[str(exc)] += 1
            continue
        if any((t + h) // 60 * 60 not in archive.cloud for h in LEADS):
            excluded["seasonal_probe_missing_cloud"] += 1
            continue
        times[t] = ({"provenance": "regular"}, "eval", "fixed_seasonal_probe")
    (out / "images").mkdir()
    (out / "snapshots").mkdir()

    @cache
    def image_ref(path, brightness=False):
        digest = checksum(path)
        dest = out / "images" / (digest + ".png")
        if not dest.exists():
            shutil.copyfile(path, dest)
        value = challenger.auxiliary.brightness(path, digest) if brightness else None
        if brightness and value is None:
            raise ValueError(f"No verified infrared pixels in {path.name}")
        return (str(dest.relative_to(out)), value)

    models = (
        replay.coast_blend.load_model(),
        replay.coast_binary.load_model(),
        challenger.load_fit(),
    )
    rows = {"train": [], "eval": []}
    used = {"train": [], "eval": []}
    predictions = []
    schedules = Counter()
    for t, (r, split, schedule) in sorted(times.items()):
        snapshot, net, i, projected, vectors = archive.snapshot(
            t, r["provenance"], image_ref
        )
        name = f"snapshots/{t * 60}.json.gz"
        (out / name).write_bytes(gzip.compress(encode(snapshot), mtime=0))
        if split == "eval":
            probabilities = incumbent(
                t, net, i, projected, vectors, archive.readings, models
            )
            predictions.extend((iso(t), h, probabilities[str(h)]) for h in LEADS)
            schedules[schedule] += 1
        for h in LEADS:
            y = target_label(archive.readings, t, h)
            if r["provenance"] != "regular" and int(r[f"rain_{h}m"]) != y:
                raise ValueError(f"Truth differs from gauge archive at {iso(t)} +{h}")
            rows[split].append((iso(t), h, name, y))
        used[split].append(t)
    gap = dry_break(archive.readings, max(used["train"]) + 66, min(used["eval"]) - 1800)
    for split, records in rows.items():
        write_rows(
            out / (split + ".csv.gz"),
            ("issue_utc", "lead_min", "snapshot", "rain"),
            records,
        )
    write_rows(
        out / "incumbent.csv.gz", ("issue_utc", "lead_min", "p_rain"), predictions
    )
    files = sorted(p for p in out.rglob("*") if p.is_file())
    episodes = wet_episodes(archive.readings)
    manifest = {
        "version": VERSION,
        "status": "provisional seasonal coverage",
        "repository_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, text=True
        ).strip(),
        "timezone": "UTC",
        "leads_minutes": LEADS,
        "source_index_sha256": checksum(historical),
        "builder_sha256": {
            n: checksum(Path(__file__).with_name(n))
            for n in ("build.py", "sensor_archive.py", "score.py")
        },
        "incumbent_model": challenger.MODEL,
        "incumbent_fit_sha256": challenger.FIT_SHA256,
        "blend_sha256": replay.coast_blend.DIGEST,
        "source_timing": "Historical observation cutoffs and previous-day forecast cycles. Receipt times simulated.",
        "low_cloud": "NOAA GFS 0.25 degree nearest grid at both sites, latest nominal cycle at least 24h before target hour",
        "train_end_exclusive": iso(CUTOFF),
        "eval_start_inclusive": iso(RESUME),
        "eval_end_exclusive": iso(END),
        "confirmed_dry_gap_utc": gap,
        "stats": {
            k: calendar_stats(v, archive.readings, episodes) for k, v in used.items()
        },
        "eval_collection": dict(schedules),
        "excluded": dict(excluded),
        "sha256": {str(p.relative_to(out)): checksum(p) for p in files},
    }
    (out / "manifest.json").write_bytes(encode(manifest))
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("coverage", "raw", "cache", "station-cache"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--output", type=Path, default=DEFAULT_DATA)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    destination = args.output / VERSION
    with tempfile.TemporaryDirectory(dir=args.output) as temp:
        out = Path(temp) / VERSION
        out.mkdir()
        manifest = build(args, out)
        if destination.exists():
            if checksum(destination / "manifest.json") != checksum(
                out / "manifest.json"
            ) or any(
                checksum(destination / k) != v for k, v in manifest["sha256"].items()
            ):
                raise ValueError(
                    "Version already exists with different content. Choose a new output root."
                )
        else:
            out.rename(destination)
    print(json.dumps(manifest["stats"], indent=2), flush=True)


if __name__ == "__main__":
    main()
