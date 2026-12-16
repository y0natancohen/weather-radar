"""Inspect operational evidence, create a verified backup, or restore to a new directory.

python serving/source_health.py status --root /data/sources --hours 24
python serving/source_health.py archive --root /data/sources --destination /backup/weather
python serving/source_health.py verify --destination /backup/weather
python serving/source_health.py restore --destination /backup/weather --target /data/restored
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import sqlite3
import tempfile
import time
import zlib
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path

TILES = ("radar", "infrared")
# Expected intervals describe observation coverage. Special airport reports are event-driven.
INTERVAL = {"radar": 300, "coast_minute": 60, "municipal": 600, "infrared": 1800,
            "gfs": 3600, "sounding": 43200, "station": 600}
EXPECTED = {
    "radar": ("ims",), "coast_minute": ("299",), "station": ("178", "54", "124", "46", "275"),
    "municipal": tuple("224 556 557 558 559 560 562 563 564 565 636 647".split()),
    "metar": ("LLBG",), "infrared": ("mtg_fd:ir105_hrfi",), "sounding": ("40179",),
    "gfs": ("onshore", "offshore"),
}
RADAR_AGES = (1500, 1200, 900, 600)


def readonly(path):
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=10)


def percentile(values, probability):
    if not values:
        return None
    return sorted(values)[max(0, math.ceil(len(values) * probability) - 1)]


def slots(start, end, interval):
    return range(-(-start // interval) * interval, end + 1, interval)


def window_report(db, start, end):
    schedule = list(slots(start, end, 300))
    inputs = defaultdict(dict)
    for source, key, observed, received in db.execute(
        "SELECT source,key,observed,MIN(received) FROM revision "
        "WHERE observed BETWEEN ? AND ? AND received<=? GROUP BY source,key,observed",
        (start - 5 * 3600, end, end),
    ):
        inputs[source, key][observed] = received
    latest = {(s, k): obs for s, k, obs in db.execute(
        "SELECT source,key,MAX(observed) FROM revision WHERE received<=? AND observed<=? GROUP BY source,key",
        (end, end))}
    sources = {}
    for source, key in sorted(set(inputs) | set(latest) | {(s, k) for s, keys in EXPECTED.items() for k in keys}):
        samples = inputs[source, key]
        known = latest.get((source, key))
        in_window = {ts: receipt for ts, receipt in samples.items() if ts >= start}
        interval = 300 if (source, key) == ("station", "275") else INTERVAL.get(source)
        expected = len(slots(start, end, interval)) if interval else None
        lag = [r - ts for ts, r in in_window.items()]
        sources.setdefault(source, {})[key] = dict(
            latest_valid_time=known, age_seconds=end-known if known is not None else None,
            unique_times=len(in_window), expected_times=expected,
            scheduled_times_present=sum(t % interval == 0 for t in in_window) if interval else None,
            first_receipt_minus_valid_seconds_p50=percentile(lag, .5),
            first_receipt_minus_valid_seconds_p95=percentile(lag, .95),
        )
    radar = inputs["radar", "ims"]
    ready = {"grid": set(), "coast": set()}
    postissue, missing = 0, 0
    # Evaluate existence at the same delayed cutoffs as live_client.cached_inputs.
    # A measured zero qualifies. Per-feature missing values still follow the model contract.
    station_rows = {}
    for (s, key), times in inputs.items():
        if s == "station":
            for t, receipt in times.items():
                station_rows[t] = min(receipt, station_rows.get(t, receipt))
    for issue in schedule:
        stamps = [issue - age for age in RADAR_AGES]
        if not all(t in radar for t in stamps):
            missing += 1
            continue
        if any(radar[t] > issue for t in stamps):
            postissue += 1
            continue
        ready["grid"].add(issue)
        first = issue // 600 * 600 - 260 * 60
        gauges = (any(first <= t <= issue - 1800 and r <= issue for t, r in station_rows.items())
                  and any(first - 240 <= t <= issue - 1200 and r <= issue for t, r in inputs["coast_minute", "299"].items()))
        if gauges:
            ready["coast"].add(issue)
    products = {}
    production = {}
    gaps = Counter()
    tracked = 0
    for product, eligible in ready.items():
        published = {}
        for issue, payload in db.execute(
            "SELECT issued,payload FROM issue WHERE product=? AND issued BETWEEN ? AND ?",
            (product, start, end)
        ):
            event = json.loads(zlib.decompress(payload))
            ts = event["published_at"]
            if ts <= end:
                if ts < issue:
                    raise ValueError("Forecast publication precedes issue")
                published[issue] = ts
        skipped = {issue: reason for issue, reason in db.execute(
            "SELECT issued,reason FROM skipped WHERE product=? AND issued BETWEEN ? AND ?",
            (product, start, end)) if issue not in published}
        lag = [ts - issue for issue, ts in published.items()]
        products[product] = dict(
            scheduled=len(schedule), receipt_eligible=len(eligible), published=len(published),
            published_receipt_eligible=len(eligible.intersection(published)),
            eligible_published_within_60s=sum(t in eligible and ts - t <= 60 for t, ts in published.items()),
            eligible_unpublished=len(eligible - published.keys()),
            skipped_by_reason=dict(Counter(skipped.values())), unaccounted=len(set(schedule) - published.keys() - skipped.keys()),
            publication_lag_p50_seconds=percentile(lag, .5), publication_lag_p95_seconds=percentile(lag, .95),
        )
        seen = {}
        for issue, payload in db.execute(
            "SELECT issued,payload FROM issue WHERE product=? AND issued BETWEEN ? AND ?",
            ("production_" + product, start, end),
        ):
            snapshot = json.loads(zlib.decompress(payload))
            first_seen = snapshot["archived_at"]
            if first_seen <= end:
                seen[issue] = first_seen
                if product == "coast" and "input_health" in snapshot:
                    tracked += 1
                    gaps.update(set(snapshot["input_health"]["gaps"]))
        # The observer runs after publication. Its receipt lag gives an upper bound.
        production[product] = dict(
            scheduled=len(schedule), observed=len(seen), common_with_candidate=len(seen.keys() & published.keys()),
            production_only=len(seen.keys() - published.keys()), candidate_only=len(published.keys() - seen.keys()),
            first_seen_lag_p95_seconds=percentile([ts - issue for issue, ts in seen.items()], .95),
        )
    production["coast"]["input_health"] = {
        "tracked": tracked, "untracked": production["coast"]["observed"] - tracked,
        "issues_with_gap": dict(gaps),
    }
    return dict(start_utc_epoch=start, end_utc_epoch=end, sources=sources, products=products,
                production_observer=production, radar_quartet=dict(
                    on_time=len(ready["grid"]), complete_only_after_issue=postissue,
                    incomplete_as_of_report_end=missing))


def status(root, hours, as_of):
    if not math.isfinite(hours) or hours <= 0:
        raise ValueError("Window hours must be positive")
    with closing(readonly(root / "sources.sqlite3")) as db:
        db.row_factory = sqlite3.Row
        db.execute("BEGIN")
        result = window_report(db, as_of - math.ceil(hours * 3600) + 1, as_of)
        result["current_poll_state"] = [dict(row) for row in db.execute("SELECT * FROM poll ORDER BY key")]
    usage = shutil.disk_usage(root)
    size = 0
    for p in root.rglob("*"):
        try:
            if p.is_file():
                size += p.stat().st_size
        except FileNotFoundError:
            # Writers atomically rename in-progress imagery and snapshots.
            continue
    result["disk"] = dict(files_bytes=size, filesystem_free_bytes=usage.free, filesystem_total_bytes=usage.total)
    return result


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def tile_path(root, checksum):
    if not isinstance(checksum, str) or not re.fullmatch(r"[0-9a-f]{64}", checksum):
        raise ValueError("Invalid tile checksum in backup metadata")
    return root / "tiles" / checksum[:2] / checksum


def tile_digests(db_path):
    with closing(readonly(db_path)) as db:
        if db.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
            raise ValueError("Snapshot failed SQLite integrity check")
        return [json.loads(row[0]) for row in db.execute(
            "SELECT DISTINCT value FROM revision WHERE source IN (?,?) ORDER BY value", TILES)]


def verified_copy(src, dst, checksum):
    if dst.is_file() and digest(dst) == checksum:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=dst.parent, delete=False) as out:
        temp = Path(out.name)
    try:
        with src.open("rb") as incoming, temp.open("wb") as outgoing:
            shutil.copyfileobj(incoming, outgoing)
            outgoing.flush()
            os.fsync(outgoing.fileno())
        if digest(temp) != checksum:
            raise ValueError("Archive checksum mismatch: " + dst.name)
        os.replace(temp, dst)
    finally:
        temp.unlink(missing_ok=True)


def disjoint(a, b):
    a, b = a.resolve(), b.resolve()
    if a.is_relative_to(b) or b.is_relative_to(a):
        raise ValueError("Live, archive and restore directories must be separate")


def archive(root, destination):
    disjoint(root, destination)
    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination) as tmp:
        snapshot = Path(tmp) / "sources.sqlite3"
        with closing(readonly(root / "sources.sqlite3")) as db, closing(sqlite3.connect(snapshot)) as target:
            db.backup(target, pages=256)
            target.execute("PRAGMA journal_mode=DELETE")
        tiles = tile_digests(snapshot)
        for checksum in tiles:
            verified_copy(tile_path(root, checksum), tile_path(destination, checksum), checksum)
        database = digest(snapshot)
        db_path = destination / "snapshots" / (database + ".sqlite3")
        verified_copy(snapshot, db_path, database)
        receipt = {"database_sha256": database, "tile_count": len(tiles)}
        manifest = Path(tmp) / "latest.json"
        manifest.write_text(json.dumps(receipt, sort_keys=True) + "\n")
        # Earlier immutable snapshots stay addressable by their SHA. Switch only after full verification.
        os.replace(manifest, destination / "latest.json")
        return receipt


def verify(destination, database=None):
    if database is None:
        database = json.loads((destination / "latest.json").read_text())["database_sha256"]
    if not re.fullmatch(r"[0-9a-f]{64}", database):
        raise ValueError("Invalid snapshot checksum")
    snapshot = destination / "snapshots" / (database + ".sqlite3")
    if digest(snapshot) != database:
        raise ValueError("Archived database checksum mismatch")
    tiles = tile_digests(snapshot)
    for checksum in tiles:
        if digest(tile_path(destination, checksum)) != checksum:
            raise ValueError("Archived tile checksum mismatch")
    return snapshot, tiles


def restore(destination, target, database=None):
    disjoint(target, destination)
    if target.exists():
        raise FileExistsError("Restore target already exists")
    snapshot, tiles = verify(destination, database)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        recovery = Path(tmp) / "restored"
        recovery.mkdir()
        for checksum in tiles:
            verified_copy(tile_path(destination, checksum), tile_path(recovery, checksum), checksum)
        verified_copy(snapshot, recovery / "sources.sqlite3", snapshot.stem)
        with closing(sqlite3.connect(recovery / "sources.sqlite3")) as db:
            db.execute("PRAGMA journal_mode=WAL")
        recovery.rename(target)
    return dict(database_sha256=snapshot.stem, tile_count=len(tiles))


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    actions = cli.add_subparsers(dest="action", required=True)
    health = actions.add_parser("status", help="Show UTC windows, input coverage and device usage")
    health.add_argument("--root", type=Path, required=True)
    health.add_argument("--hours", type=float, default=24)
    health.add_argument("--as-of", type=int, help="UTC epoch seconds; poll and disk state always describe now")
    backup = actions.add_parser("archive", help="Create or reuse a content-addressed verified backup")
    backup.add_argument("--root", type=Path, required=True)
    for name in ("archive", "verify", "restore"):
        parser = backup if name == "archive" else actions.add_parser(name)
        parser.add_argument("--destination", type=Path, required=True)
        if name != "archive":
            parser.add_argument("--database", help="Historical snapshot SHA; defaults to latest")
        if name == "restore":
            parser.add_argument("--target", type=Path, required=True, help="New local directory")
    args = cli.parse_args()
    if args.action == "status":
        result = status(args.root, args.hours, args.as_of if args.as_of is not None else int(time.time()))
    elif args.action == "archive":
        result = archive(args.root, args.destination)
    elif args.action == "verify":
        snapshot, tiles = verify(args.destination, args.database)
        result = dict(database_sha256=snapshot.stem, tile_count=len(tiles))
    else:
        result = restore(args.destination, args.target, args.database)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
