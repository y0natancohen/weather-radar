"""Trace input availability, intervene on recorded features and replay the Kfar path."""

import argparse
import gzip
import json
import sqlite3
import sys
import zlib
from collections import Counter
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [
    str(ROOT / "research/coast-benchmark"),
    str(ROOT / "research/51-coast-aux-replay"),
]


def audit_ledger(path, cutoff):
    """Run with system Python on the ledger host. Only aggregate counts leave the host."""
    counts = Counter()
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("BEGIN")
        metar = {
            i: json.loads(v)
            for i, v in db.execute(
                "SELECT id,value FROM revision WHERE source='metar' AND received<=?",
                (cutoff,),
            )
        }
        for (raw,) in db.execute(
            "SELECT payload FROM issue WHERE product='production_coast' AND issued<=?",
            (cutoff,),
        ):
            data = json.loads(zlib.decompress(raw))
            if (
                data["model"] != "coast_phase51_full_strength"
                or data["archived_at"] > cutoff
            ):
                continue
            counts["issues"] += 1
            request = data["leads"][0]["request"]
            donor = request["subsets"]["kfar_peers"]
            counts["no_donor"] += not donor
            counts["active15_no_donor"] += not donor and request["active"]
            counts["donor_with_rain"] += any(
                v > 0 for k, v in donor.items() if k.startswith("peer_")
            )
            counts["no_noncoast_surface"] += not request["subsets"][
                "without_coast_surface"
            ]
            latest = data["kfar_latest_observed"]
            counts["kfar_missing"] += latest is None
            counts["kfar_before_cutoff"] += (
                latest is not None and latest < data["station_cutoff"]
            )
            for ref in data["phase51"]["input_revisions"]:
                if ref["source"] == "metar" and ref["revision"] in metar:
                    obs = metar[ref["revision"]]
                    counts["cavok_no_rain_code"] += (
                        obs["rain"] is None and "CAVOK" in obs["raw"].split()
                    )
    return counts


def audit_export(path):
    import challenger
    from rain_target import require_target

    with gzip.open(path, "rt") as stream:
        data = json.load(stream)
    require_target(data)
    fit = challenger.load_fit()
    groups = tuple(challenger.auxiliary.GROUPS)
    observed = Counter()
    changed = Counter()
    for stamp, issue in data["production"].items():
        if issue["model"] != challenger.MODEL:
            continue
        meta = issue["phase51"]
        if (
            meta["input_as_of"] != int(stamp)
            or meta["fit_sha256"] != challenger.FIT_SHA256
        ):
            raise ValueError("Unexpected cutoff or production fit")
        if any(row["received"] > int(stamp) for row in meta["input_revisions"]):
            raise ValueError("Future input")
        packet = meta["packet"]
        active = meta["active"]
        issued = {str(h): p for h, p, _ in issue["leads"]}
        rebuilt = challenger.forecast(packet, active, fit, full_strength=True)
        if any(abs(issued[h] - rebuilt[h]) > 1e-12 for h in rebuilt):
            raise ValueError("Archived probabilities do not match release")
        observed["issues"] += 1
        for h in active:
            observed["active_" + h] += active[h]
        for group in groups:
            observed[group] += any(
                v is not None for v in packet["features"]["15"][group]
            )
            features = {
                h: dict(x, **{group: [None] * len(x[group])})
                for h, x in packet["features"].items()
            }
            masked = challenger.forecast(
                dict(packet, features=features), active, fit, full_strength=True
            )
            changed[group] += sum(abs(masked[h] - rebuilt[h]) > 1e-12 for h in active)
        metar = packet["features"]["15"]["metar"]
        observed["metar_rain"] += metar[3] is not None
        observed["any_low_cloud"] += any(
            packet["features"][h]["gfs"][i] is not None for h in active for i in (4, 9)
        )
        observed["metar_rain_dry"] += metar[3] == 0
    return {"observed_issues": dict(observed), "changed_predictions": dict(changed)}


def latest_history(rows):
    # Emulate a 25-minute delay on a copy. This maps historical Kfar rain into
    # the model's fixed offsets while leaving the source archive untouched.
    for row in rows:
        if row["sid"] != "275":
            yield row
        else:
            stamp = datetime.strptime(row["date_for_sort"], "%Y%m%d%H%M")
            slot = stamp + timedelta(minutes=25)
            yield {
                "sid": "275",
                "Rain": row.get("Rain"),
                "date_for_sort": slot.strftime("%Y%m%d%H%M"),
            }


def benchmark(directory):
    import previous_experiments as frozen
    from score import LEADS, Benchmark, brier, read_values
    from sensor_archive import csv_rows, json_rows, minute

    dataset = Benchmark(directory)
    path = dataset.verified("eval.csv.gz")
    truth = read_values(path, "rain")
    locked = read_values(dataset.verified("incumbent.csv.gz"), "p_rain")
    models = (
        frozen.replay.coast_binary.load_model(),
        frozen.replay.coast_blend.load_model(),
        frozen.challenger.load_fit(),
    )
    radar = frozen.radar_images(dataset, {"coast": frozen.lc.SITES["coast"]})
    predictions = {
        name: {} for name in ("full", "kfar_delayed", "kfar_removed", "kfar_history55")
    }
    for stamp, name in sorted(
        {(r["issue_utc"], r["snapshot"]) for r in csv_rows(path)}
    ):
        s = json_rows(dataset.verified(name))
        if s["issue_utc"] != stamp:
            raise ValueError("Snapshot clock mismatch")
        rows = s["station_records"]
        cutoff = minute(stamp) - 55
        delayed = [
            row
            for row in rows
            if row["sid"] != "275" or frozen.lc.minute(row["date_for_sort"]) <= cutoff
        ]
        removed = [row for row in rows if row["sid"] != "275"]
        for key, records in (
            ("full", rows),
            ("kfar_delayed", delayed),
            ("kfar_removed", removed),
            ("kfar_history55", list(latest_history(delayed))),
        ):
            output = frozen.forecast(dict(s, station_records=records), radar, models)
            for h in LEADS:
                predictions[key][stamp, h] = output[str(h)]["champion"]
    if predictions["full"] != locked:
        raise ValueError("Reference differs from frozen incumbent")
    if predictions["kfar_delayed"] != predictions["kfar_removed"]:
        raise ValueError("Delaying Kfar and removing Kfar differ")
    return {
        name: {
            "brier": brier(truth, values),
            "changed": sum(abs(values[k] - locked[k]) > 1e-12 for k in truth),
            "by_lead": {
                h: sum((values[k] - truth[k]) ** 2 for k in truth if k[1] == h)
                / sum(k[1] == h for k in truth)
                for h in LEADS
            },
        }
        for name, values in predictions.items()
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--benchmark", type=Path)
    choice.add_argument("--ledger", type=Path)
    choice.add_argument("--snapshot", type=Path)
    parser.add_argument("--cutoff", type=int, default=1797450300)
    args = parser.parse_args()
    if args.ledger:
        result = audit_ledger(args.ledger, args.cutoff)
    elif args.snapshot:
        result = audit_export(args.snapshot)
    else:
        result = benchmark(args.benchmark)
    print(json.dumps(result, indent=2, allow_nan=False))
