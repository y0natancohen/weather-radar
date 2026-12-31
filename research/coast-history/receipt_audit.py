"""Audit archived production inputs against the December 30 Coast history."""

import argparse
import csv
import gzip
import hashlib
import json
import sqlite3
import sys
import zlib
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing, contextmanager
from pathlib import Path

SOURCE = Path.home() / ".local/share/weather-radar-mobile/data/sources/sources.sqlite3"
HISTORY = "55e1334f4a87246cad23e2c9e1f839032b70121279e54ffdf0ca242ca46fc81e"
PINS = {
    "champion": "304ffb7601bd6cb436cc0e79e9d2ee091de8f3eaa7ca3c5b5e9dfed129400e9b",
    "grid": "669123830208cd75a987295e68654cef40065b235e3b33a124ccfbf862411813",
    "station": "c7b3869d7c24c7d7ca98136935f07dca74bd3161183592dcca5259c77abd9782",
    "revisions": "549026267e2c8571ff218965fc2de3f8f7eed72e55eed17f64ae322833f56102",
}
FIRST, LAST = 1797571500, 1798609200


@contextmanager
def capture_stream():
    with closing(
        sqlite3.connect(SOURCE.as_uri() + "?mode=ro", uri=True, timeout=5)
    ) as db:
        db.execute("PRAGMA query_only=ON")
        db.execute("BEGIN")
        with gzip.GzipFile(fileobj=sys.stdout.buffer, mode="wb", mtime=0) as stream:
            yield db, stream


def capture(product):
    if product not in ("coast", "grid", "champion"):
        raise ValueError("Unexpected product")
    with capture_stream() as (db, stream):
        query = "SELECT issued,payload FROM issue WHERE product=? AND issued BETWEEN ? AND ? ORDER BY issued"
        for t, payload in db.execute(query, ("production_" + product, FIRST, LAST)):
            row = json.loads(zlib.decompress(payload))
            if row["issue_time"] != t or t % 300:
                raise ValueError("Off-schedule record")
            keys = ["issue_time", "model", "published_at", "archived_at"]
            if product == "coast":
                keys += ["motion", "phase51", "leads", "station", "station_cutoff"]
            else:
                keys += ["grid", "scan_time"]
                keys += [
                    key for key in ("coast_cell", "station_radar_30") if key in row
                ]
            keep = {k: row[k] for k in keys}
            if product == "coast":
                keep["has_manifest"] = "inputs" in row
            else:
                x, y = 461 - row["grid"]["x0"], 463 - row["grid"]["y0"]
                keep["wet"] = {
                    r["minutes"]: r["wet_probability"][y][x]
                    for r in row["leads"]
                    if r["target_time"] == t + 60 * r["minutes"]
                }
            keep["payload_sha256"] = hashlib.sha256(payload).hexdigest()
            stream.write((json.dumps(keep, allow_nan=False) + "\n").encode())


def revisions():
    with capture_stream() as (db, stream):
        query = """SELECT id,source,key,observed,received,
            CASE WHEN source IN ('station','coast_minute') THEN value ELSE NULL END
            FROM revision WHERE source IN ('station','coast_minute','gfs','metar','infrared','sounding')
            AND observed BETWEEN ? AND ? AND received<=? ORDER BY observed,id"""
        for row in db.execute(query, (FIRST - 22 * 3600, LAST + 3600, LAST)):
            stream.write((json.dumps(row, allow_nan=False) + "\n").encode())


def checked(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Unexpected archive {path.name}")
    return path


def captured(folder, name):
    return gzip.open(checked(folder / (name + ".gz"), PINS[name]))


def save(folder, name, rows):
    target = folder / (name + ".csv")
    path = target.with_suffix(".tmp")
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    path.replace(target)


def inputs(history, folder):
    import numpy as np

    with np.load(checked(history, HISTORY), allow_pickle=False) as d:
        png, offsets, times, sha = (
            d[k] for k in ("scan_png", "scan_start", "scan_time", "scan_sha256")
        )
        t = d["issue"]
        keys = t[(t >= FIRST) & (d["timing"] == "on_time") & (d["y"] >= 0).all(1)]
    station = read_product(folder, "station")
    with (folder / "status.csv").open() as file:
        eligible = [
            int(row["issue"])
            for row in csv.DictReader(file)
            if row["status"] == "cutoff_replay_eligible"
        ]
    np.testing.assert_array_equal(keys, eligible)
    for key in eligible:
        frames = []
        for stamp in range(key - 1500, key - 599, 300):
            i = np.searchsorted(times, stamp)
            raw = png[offsets[i] : offsets[i + 1]].tobytes()
            if times[i] != stamp or hashlib.sha256(raw).hexdigest() != sha[i].decode():
                raise ValueError("Radar mismatch")
            frames.append(raw)
        yield key, frames, station[key]


def replay(history, folder):
    import numpy as np
    import replay82

    def jobs():
        for t, images, record in inputs(history, folder):
            yield t, images, [r["wet_probability"] for r in record["leads"]]

    with ProcessPoolExecutor(
        5, initializer=replay82.archive.grid.live.cv2.setNumThreads, initargs=(1,)
    ) as pool:
        rows = []
        for i, result in enumerate(pool.map(replay82.replay, jobs(), chunksize=8)):
            rows.append(result)
            if i % 100 == 0:
                print("Replayed", i + 1, flush=True)
    stamps, rates, bars, direct = map(np.asarray, zip(*rows, strict=True))
    np.testing.assert_array_equal(1 - direct, bars[:, 1, :, 0])
    np.testing.assert_array_equal(bars[:, 0, :, 0], bars[:, 1, :, 0])
    with (folder / "direct.npz").open("xb") as dest:
        np.savez(
            dest,
            issue=stamps,
            direct=direct,
            rates=rates,
            candidate=bars[:, 1],
            v7=bars[:, 0],
        )


def read_product(folder, name):
    result = {}
    with captured(folder, name) as stream:
        for row in map(json.loads, stream):
            t = row["issue_time"]
            if (
                t in result
                or t % 300
                or not FIRST <= t <= LAST
                or row["published_at"] < t
                or row["published_at"] > row["archived_at"]
            ):
                raise ValueError("Invalid publication")
            result[t] = row
    return result


def audit(history, folder):
    import challenger
    import coast_binary
    import coast_blend
    import coast_spatial
    import numpy as np
    import replay82

    with np.load(checked(history, HISTORY), allow_pickle=False) as d:
        t = d["issue"]
        use = t > t[d["matched_split"] > 0].max()
        keys = t[use].tolist()
        if (
            keys[0] != FIRST
            or keys[-1] != LAST
            or len(keys) != 2779
            or FIRST <= t[d["matched_split"] == 1].max() + 64 * 60
        ):
            raise ValueError("Unexpected schedule")
        scans = {
            stamp: (digest.decode(), received)
            for stamp, digest, received in zip(
                d["scan_time"], d["scan_sha256"], d["scan_received"], strict=True
            )
        }
        timing = d["timing"][use]
        complete = (d["y"][use] >= 0).all(axis=1)
        heavy = (d["y"][use, 1:] >= 3).sum(axis=1)
        ticks = d["ticks"][use]
    station = read_product(folder, "station")
    with captured(folder, "revisions") as stream:
        refs = {row[0]: row[1:5] for row in map(json.loads, stream)}
    gauge = {}
    versions = defaultdict(list)
    for revision, (source, key, observed, received) in refs.items():
        if source not in ("station", "coast_minute"):
            versions[source, key, observed].append((received, revision))
        if (
            source == "coast_minute"
            and key == "299"
            and (observed not in gauge or received < gauge[observed])
        ):
            gauge[observed] = received
    motion_lock = hashlib.sha256(Path(coast_spatial.__file__).read_bytes()).hexdigest()
    weather = challenger.load_fit()
    binary, blend = coast_binary.load_model(), coast_blend.load_model()
    rows = []
    for i, t in enumerate(keys):
        radar = [
            {"observed": k, "sha256": scans[k][0]}
            for k in range(t - 1500, t - 599, 300)
        ]
        receipts = [scans[v["observed"]][1] for v in radar]
        on_time = all(0 < r <= t for r in receipts)
        if on_time != (timing[i] == "on_time"):
            raise ValueError("Receipt mismatch")
        same = False
        if t in station:
            record = station[t]
            replay82.predictor.check_station(record, coast_spatial.MODEL)
            replay82.predictor.check_clock(record)
            if record["station_cutoff"] != t - 1800 or record["has_manifest"]:
                raise ValueError("Unexpected direct station provenance")
            meta = record["phase51"]
            motion = record["motion"]
            if (
                meta["input_as_of"] != t
                or motion["input_as_of"] != t
                or meta["fit_sha256"] != challenger.FIT_SHA256
                or meta["baseline_lock_sha256"] != coast_blend.DIGEST
            ):
                raise ValueError("Station identity mismatch")
            for v in meta["input_revisions"]:
                if (
                    refs[v["revision"]]
                    != [v[k] for k in ("source", "key", "observed", "received")]
                    or not 0 < v["received"] <= t
                    or v["revision"]
                    != max(
                        revision
                        for received, revision in versions[
                            v["source"], v["key"], v["observed"]
                        ]
                        if received <= t
                    )
                ):
                    raise ValueError("Unverified weather input")
            same = "radar" in motion and motion["radar"] == radar
            if same != on_time:
                raise ValueError("Archived motion input differs")
            if same:
                base = meta["packet"]["champion"]["probability"]
                for r in record["leads"]:
                    h = r["lead_minutes"]
                    request = r["request"]
                    if (
                        request["lead_minutes"] != h
                        or request["active"] != meta["active"][str(h)]
                        or r["lock_sha256"] != motion_lock
                    ):
                        raise ValueError("Invalid archived expert")
                    p = coast_blend.predict(blend, binary, **request)["wet_probability"]
                    if abs(p - base[str(h)]) > 1e-12:
                        raise ValueError("Phase 49 expert disagreement")
                corrected = challenger.forecast(
                    meta["packet"], meta["active"], weather, full_strength=True
                )
                np.testing.assert_allclose(
                    [corrected[str(h)] for h in (15, 30, 60)],
                    motion["phase51_probabilities"],
                    rtol=0,
                    atol=1e-12,
                )
        if not complete[i]:
            status = "incomplete_targets"
        elif not on_time:
            status = "late_radar" if timing[i] == "late" else "unknown_radar_receipt"
        elif not same:
            status = "no_matching_station"
        else:
            status = "cutoff_replay_eligible"
            if (ticks[i] < 0).any():
                raise ValueError("Incomplete timeline")
        rows.append(
            {
                "issue": t,
                "status": status,
                "station_record": int(t in station),
                "station_exact_radar": int(same),
                "radar": timing[i],
                "complete": int(complete[i]),
                "future_heavy": int(heavy[i]),
                "collector_complete_hour": int(
                    all(
                        stamp in gauge and gauge[stamp] <= t
                        for stamp in range(t - 79 * 60, t - 19 * 60, 60)
                    )
                ),
            }
        )
    print(Counter(r["status"] for r in rows))
    print(
        sum(r["future_heavy"] for r in rows if r["status"] == "cutoff_replay_eligible")
    )
    save(folder, "status", rows)


def station_inputs(job):
    import io

    import coast_spatial
    import live_client as lc
    import numpy as np
    from extra_reference import cv2, image_fields

    cv2.setNumThreads(1)
    t, first, rows, readings, images, record = job
    issue = t // 60
    raw = [io.BytesIO(png) for png in images]
    projections, scans = lc.radar_fields(issue, raw)
    data = lc.observation_panel(issue, first, rows, readings)
    for stamp, values in scans.items():
        data["radar"][(stamp - first) // 5, 0] = values
    net = lc.Network(data, first)
    reference_match = True
    features_match = True
    for lead in record["leads"]:
        h = lead["lead_minutes"]
        request = lead["request"]
        slot = next(lc.packets(net, np.array([(issue - first) // 5]), h))
        probs, active, _ = lc.reference(h, [issue], {issue: projections}, readings)
        reference_match &= (
            bool(active[0]) == request["active"]
            and abs(1 - probs[0, 0] - request["reference_wet_probability"]) <= 1e-10
        )
        features_match &= (
            slot["features"] == request["features"]
            and slot["subsets"] == request["subsets"]
        )
    patches, velocity = coast_spatial.project_frames(
        [image_fields(frame) for frame in raw]
    )
    motion = coast_spatial.predict(
        record["motion"]["phase51_probabilities"], patches, velocity
    )
    residual = np.max(
        abs(motion - [lead["wet_probability"] for lead in record["leads"]])
    )
    return {
        "issue": t,
        "station_features": int(features_match),
        "gauge_reference": int(reference_match),
        "motion_residual": float(residual),
    }


def raw_audit(history, folder):
    from bisect import bisect_left, bisect_right

    with captured(folder, "revisions") as stream:
        revisions = [
            (obs, id, source, key, received, json.loads(raw))
            for id, source, key, obs, received, raw in map(json.loads, stream)
            if source in ("station", "coast_minute")
        ]
    stamps = [r[0] for r in revisions]

    def jobs():
        for t, frames, station in inputs(history, folder):
            issue = t // 60
            first = issue - issue % 10 - 260
            rows, readings = {}, {}
            for obs, _, source, key, received, value in revisions[
                bisect_left(stamps, (first - 4) * 60) : bisect_right(stamps, t - 1200)
            ]:
                if received <= t:
                    if source == "station" and first * 60 <= obs <= t - 1800:
                        rows[obs, key] = value
                    elif source == "coast_minute" and key == "299":
                        readings[obs // 60] = value
            if not rows or not readings:
                raise ValueError("No as-of station or gauge history")
            yield t, first, [rows[k] for k in sorted(rows)], readings, frames, station

    with ProcessPoolExecutor(2) as pool:
        rows = []
        for i, result in enumerate(pool.map(station_inputs, jobs(), chunksize=8)):
            rows.append(result)
            if i % 100 == 0:
                print(
                    "Checked",
                    i + 1,
                    Counter(
                        (r["station_features"], r["gauge_reference"]) for r in rows
                    ),
                    max(r["motion_residual"] for r in rows),
                    flush=True,
                )
    save(folder, "raw", rows)


def public_product(folder, name):
    from predictor import probability, station_cell

    rows = read_product(folder, name)
    for t, row in rows.items():
        wet = row["wet"]
        if (
            row["scan_time"] != t - 600
            or set(wet) != {"0", "15", "30", "60"}
            or not all(map(probability, wet.values()))
        ):
            raise ValueError("Incomplete recorded forecast")
        cell = station_cell(row["grid"])
        if name == "champion" and row["coast_cell"] not in (None, cell):
            raise ValueError("Unexpected matched location")
    return rows


def verify(history, folder):
    import numpy as np
    from predictor import wet30, wet60

    # Compare historical quarter-weight decisions even after the serving policy changes.
    policy = json.loads((Path(__file__).resolve().parents[1] / "82-quarter/thresholds.json").read_bytes())

    with (folder / "status.csv").open() as stream:
        status = list(csv.DictReader(stream))
    eligible = [
        int(r["issue"]) for r in status if r["status"] == "cutoff_replay_eligible"
    ]
    with np.load(checked(history, HISTORY), allow_pickle=False) as source:
        t = source["issue"]
        np.testing.assert_array_equal([int(r["issue"]) for r in status], t[t >= FIRST])
        np.testing.assert_array_equal(
            eligible,
            t[
                (t >= FIRST)
                & (source["timing"] == "on_time")
                & (source["y"] >= 0).all(1)
            ],
        )
        issue = np.asarray(eligible)
        y = source["y"][np.searchsorted(t, issue), 1:]
        target = issue[:, None] + 60 * np.asarray([15, 30, 60])
        print(
            "Wet",
            (y > 0).sum(axis=0),
            "Heavy+",
            (y >= 3).sum(axis=0),
            "Heavy+ times",
            np.unique(target[y >= 3]).size,
        )
        minute = issue[:, None] - np.arange(20, 80) * 60
        receipts = source["gauge_received"][(minute - source["gauge_start"]) // 60]
        complete = ((receipts > 0) & (receipts <= issue[:, None])).all(axis=1)
        np.testing.assert_array_equal(
            complete,
            [
                bool(int(r["collector_complete_hour"]))
                for r in status
                if r["status"] == "cutoff_replay_eligible"
            ],
        )
    with (folder / "raw.csv").open() as stream:
        raw = list(csv.DictReader(stream))
    np.testing.assert_array_equal([int(r["issue"]) for r in raw], eligible)
    residual = np.array([float(r["motion_residual"]) for r in raw])
    if not np.isfinite(residual).all() or np.any((residual < 0) | (residual > 1)):
        raise ValueError("Unexpected motion residual")
    print("Motion maximum", residual.max(), "over 1e-7", np.sum(residual > 1e-7))
    print(
        "Collector reconstruction",
        Counter((r["station_features"], r["gauge_reference"]) for r in raw),
    )
    both = np.asarray(
        [r["station_features"] == r["gauge_reference"] == "1" for r in raw]
    )
    for name, use in (
        ("agreement", both),
        ("complete hour", complete),
        ("both checks and complete hour", both & complete),
    ):
        print(
            name,
            use.sum(),
            "wet",
            (y[use] > 0).sum(axis=0),
            "Heavy+",
            (y[use] >= 3).sum(axis=0),
        )
    with np.load(folder / "direct.npz", allow_pickle=False) as forecasts:
        np.testing.assert_array_equal(eligible, forecasts["issue"])
        direct = forecasts["direct"]
        if (
            direct.shape != (len(eligible), 13)
            or not ((direct >= 0) & (direct <= 1)).all()
        ):
            raise ValueError("Incomplete direct wet probabilities")
        for name in ("v7", "candidate"):
            bars = forecasts[name]
            if (
                bars.shape != (len(eligible), 13, 5)
                or not ((bars >= 0) & (bars <= 1)).all()
            ):
                raise ValueError("Incomplete class probabilities")
            np.testing.assert_array_equal(1 - direct, bars[:, :, 0])
            np.testing.assert_allclose(bars.sum(axis=2), 1, rtol=0, atol=1e-7)
    station = read_product(folder, "station")
    grid = public_product(folder, "grid")
    champion = public_product(folder, "champion")
    publication = []
    for row in status:
        t = int(row["issue"])
        if t not in champion:
            route = "absent"
        elif champion[t]["published_at"] >= t + 300:
            route = "late"
        elif champion[t]["coast_cell"] is None:
            route = "grid"
        else:
            route = "matched"
        publication.append(
            {
                "issue": t,
                "route": route,
                "model": champion[t]["model"] if t in champion else "",
                "grid_on_time": int(t in grid and grid[t]["published_at"] < t + 300),
                "station_lag": station[t]["published_at"] - champion[t]["published_at"]
                if t in station and t in champion
                else "",
            }
        )
    print("Archive routing", Counter(r["route"] for r in publication))
    choices = set(eligible)
    print(
        "Eligible routing",
        Counter((r["model"], r["route"]) for r in publication if r["issue"] in choices),
    )
    routes = [r for r in publication if r["issue"] in choices]
    fallback = np.asarray([r["route"] == "grid" for r in routes])
    lag = np.asarray([r["station_lag"] for r in routes])[fallback]
    print(
        "Fallback Heavy+",
        (y[fallback] >= 3).sum(axis=0),
        "station lag",
        np.percentile(lag, [0, 50, 100]),
    )
    versions = {
        "regional_phase64_horizons": "tel_aviv_unified_v4",
        "regional_transitions_v1": "tel_aviv_unified_v5",
        "regional_transitions_v2": "tel_aviv_unified_v6",
        "regional_transitions_v3": "tel_aviv_unified_v7",
    }
    parity = []
    for t, forecast in zip(eligible, direct, strict=True):
        g = grid[t]
        if g["published_at"] >= t + 300:
            raise ValueError("Late grid for a receipt-eligible issue")
        expert = station[t]
        wet = [r["wet_probability"] for r in expert["leads"]]
        radar30 = (
            g["wet"]["30"]
            if g["model"] == "regional_phase64_horizons"
            else g["station_radar_30"]
        )
        target = {0: g["wet"]["0"], 15: wet[0], 30: wet30(wet[1], radar30)}
        # The two earlier releases used a different +60 expert.
        if g["model"] in ("regional_transitions_v2", "regional_transitions_v3"):
            target[60] = wet60(wet[2], g["wet"]["60"])
        matched = t in champion and champion[t]["coast_cell"] is not None
        if matched:
            record = champion[t]
            if (
                record["model"] != versions[g["model"]]
                or max(expert["published_at"], g["published_at"])
                > record["published_at"]
            ):
                raise ValueError("Inconsistent published forecast")
        for h, archived in target.items():
            if matched and abs(archived - record["wet"][str(h)]) > 1e-12:
                raise ValueError("Archived anchors disagree with archived experts")
            local = forecast[h // 5]
            threshold = policy["coast" if h else "grid"]["thresholds"][str(h)]
            parity.append(
                {
                    "issue": t,
                    "lead": h,
                    "matched": int(matched),
                    "local": local,
                    "archive_experts": archived,
                    "absolute_error": abs(local - archived),
                    "changed_call": int(
                        (local >= threshold) != (archived >= threshold)
                    ),
                }
            )
    for h in (0, 15, 30, 60):
        rows = [r for r in parity if r["lead"] == h]
        delta = np.asarray([r["absolute_error"] for r in rows])
        print(
            "Lead",
            h,
            "comparisons",
            len(rows),
            "max",
            delta.max(),
            "over 1e-7",
            np.sum(delta > 1e-7),
            "over 1e-6",
            np.sum(delta > 1e-6),
            "changed",
            sum(r["changed_call"] for r in rows),
        )
    save(folder, "parity", parity)
    save(folder, "publication", publication)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command")
    commands.add_parser("capture").add_argument(
        "product", choices=("coast", "grid", "champion", "revisions")
    )
    for task in ("audit", "raw", "replay", "verify"):
        sub = commands.add_parser(task)
        sub.add_argument("history", type=Path)
        sub.add_argument("folder", type=Path)
    args = parser.parse_args()
    if args.command is None:
        parser.error("A command is required")
    if args.command == "capture":
        if args.product == "revisions":
            revisions()
        else:
            capture(args.product)
        return
    research = Path(__file__).resolve().parents[1]
    sys.path[:0] = [
        str(research / name)
        for name in (
            "82-quarter",
            "coast-transfer",
            "51-coast-aux-replay",
            "../serving",
        )
    ]
    if args.command == "raw":
        sys.path.insert(0, str(research / "49-coast-combinations"))
        raw_audit(args.history, args.folder)
    elif args.command == "audit":
        audit(args.history, args.folder)
    elif args.command == "replay":
        replay(args.history, args.folder)
    else:
        verify(args.history, args.folder)


if __name__ == "__main__":
    main()
