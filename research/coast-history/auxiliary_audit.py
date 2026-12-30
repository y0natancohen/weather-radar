"""Audit archived non-radar inputs at the builder's evaluation issue times."""

import argparse
import csv
import json
import sys
from bisect import bisect_left
from collections import Counter
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "coast-benchmark"))
import build
import sensor_archive as s
from score import Benchmark, checksum

HISTORY = "55e1334f4a87246cad23e2c9e1f839032b70121279e54ffdf0ca242ca46fc81e"
GATES = (
    "coast",
    "history",
    "surface",
    "airport",
    "sounding",
    "infrared",
    "gfs",
    "cloud",
)


def load_archive(args):
    folders = [p.parent for p in (args.coverage / "recovered").glob("*/coverage.json")]
    for p in sorted((args.coverage / "regular-2026/recovered").glob("*/coverage.json")):
        state = json.loads(p.read_bytes())
        if (
            state["radar"] == 4
            and state["infrared"] == 2
            and state["metar"] is True
            and state["station_histories_and_surface"] is True
            and state["all_verification_minutes"]
            and build.split_for(s.scan_issue(p.parent)) == "eval"
        ):
            folders.append(p.parent)
    # Radar eligibility is independent and scanned separately.
    with patch.object(s, "scan_inventory", return_value={}):
        return s.Archive(
            args.coverage, args.raw, args.cache, args.stations, set(), folders
        )


@cache
def infrared(path):
    digest = checksum(path)
    return f"images/{digest}.png", s.challenger.auxiliary.brightness(path, digest)


def audit(a, t, source, extra_air):
    first = t - t % 10 - 260
    if t in a.folders:
        rows = s.json_rows(a.folders[t] / "stations.json.gz")
    else:
        lo, hi = [bisect_left(a.station_keys, (m, "")) for m in (first, t - 29)]
        rows = [a.stations[k] for k in a.station_keys[lo:hi]]
    data = s.lc.observation_panel(t, first, rows, a.readings)
    net = s.replay.Network(data, first)
    j = (t - first) // 5 - 6
    k = j - j % 2
    wx = data["surface"][k]
    coast = [a.readings.get(m) for m in range(t - 79, t - 19)]
    checked = {
        "station_records": [
            r for r in rows if first <= s.lc.minute(r["date_for_sort"]) <= t - 30
        ],
        "coast_mm": coast,
        "coast_network_minutes": {
            s.iso(m): a.readings[m] for m in range(first - 4, t - 29) if m in a.readings
        },
        "network_gauge_rates": dict(
            zip(net.sites, net.history[j].tolist(), strict=True)
        ),
    }
    surface = np.isfinite(
        np.r_[
            wx[:, 0],
            wx[[0, 2, 3, 4], 1:3].ravel(),
            wx[1, 4],
            wx[2, 3],
            data["surface"][k - 12, 2, 3],
        ]
    ).all()
    flags = {
        "coast": None not in coast,
        "history": np.isfinite(net.history[j]).all(),
        "surface": surface,
    }
    air_source = (
        source if source else ("regular" if t in a.folders else "research_panel")
    )
    flags["airport"] = False
    # Negative panel indices wrap to future observations. The monthly extension
    # instead selected the latest eligible raw airport report before the cutoff.
    if air_source == "research_panel" and s.index(t - 20) < 0:
        stamp = next((m for m in range(t - 20, t - 121, -1) if m in a.air), None)
        if stamp is not None and all(
            a.air[stamp][k] not in ("", "M") for k in ("vsby", "relh", "sknt")
        ):
            air_source = "extended_month"
            a.extended_reports[t] = stamp
        else:
            air_source = None
    if air_source and (
        air_source != "research_panel" or np.isfinite(a.panel_air[s.index(t - 20), -1])
    ):
        try:
            at, airport = a.airport(t, air_source)
        except ValueError as exc:
            if not str(exc).startswith("Incomplete airport observation"):
                raise
        else:
            flags["airport"] = True
            checked.update(airport_observed_utc=s.iso(at), airport=airport)
    air_extra = False
    if not flags["airport"] and air_source == "research_panel":
        age = a.panel_air[s.index(t - 20), -1]
        if np.isfinite(age) and t - 20 - int(age) in extra_air:
            with patch.object(a, "air", extra_air):
                try:
                    a.airport(t, air_source)
                except ValueError as exc:
                    if not str(exc).startswith("Incomplete airport observation"):
                        raise
                else:
                    air_extra = True
    try:
        launch, upper = a.sounding(t)
    except ValueError as exc:
        if not str(exc).startswith("Incomplete sounding"):
            raise
        flags["sounding"] = False
    else:
        flags["sounding"] = np.isfinite(upper).all()
        checked.update(sounding_launch_utc=s.iso(launch), sounding=upper)
    stamp = (t - 30) // 30 * 30
    stamps = (stamp - 30, stamp)
    images = [infrared(a.ir[m]) for m in stamps if m in a.ir]
    flags["infrared"] = len(images) == 2 and all(
        v is not None and np.isfinite(v) for _, v in images
    )
    if flags["infrared"]:
        old, new = [v for _, v in images]
        checked.update(
            infrared_observed_utc=list(map(s.iso, stamps)),
            infrared=[name for name, _ in images],
            infrared_brightness_trend=[new, new - old],
        )
    targets = {h: (t + h) // 60 * 60 for h in s.LEADS}

    def valid(values, shape):
        arr = np.asarray(values, dtype=float)
        return arr.shape == shape and np.isfinite(arr).all()

    flags["gfs"] = all(m in a.gfs and valid(a.gfs[m], (2, 4)) for m in targets.values())
    flags["cloud"] = all(
        m in a.cloud and valid(a.cloud[m], (2,)) for m in targets.values()
    )
    if flags["gfs"] and flags["cloud"]:
        checked["gfs"] = {
            str(h): [
                v
                for group, cloud in zip(a.gfs[m], a.cloud[m], strict=True)
                for v in [*group, cloud]
            ]
            for h, m in targets.items()
        }
    return {
        **{k: int(v) for k, v in flags.items()},
        "airport_extra": int(air_extra),
        "missing": "|".join(k for k in GATES if not flags[k]),
    }, checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in (
        "history",
        "benchmark",
        "coverage",
        "raw",
        "cache",
        "stations",
        "output",
    ):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument(
        "--training",
        action="store_true",
        help="Audit unused training-period keys separately, including gaps in outcomes",
    )
    args = parser.parse_args()
    if checksum(args.history) != HISTORY:
        raise ValueError("History checksum mismatch")
    b = Benchmark(args.benchmark)
    controls = {
        s.minute(r["issue_utc"]): r["snapshot"]
        for r in s.csv_rows(b.verified("eval.csv.gz"))
    }
    with np.load(args.history) as d:
        gauge, start = d["gauge_tick"], int(d["gauge_start"]) // 60
        t = d["issue"] // 60
        used = d["matched_split"] > 0
        if set(t[d["matched_split"] == 1]) != set(controls) or len(controls) != 561:
            raise ValueError("Benchmark keys differ")
        used[d["regional_index"]] = True
        used[d["coast_index"]] = True
        candidates = {
            int(v)
            for v in t[~used & (d["y"] >= 0).all(1)]
            if build.split_for(int(v)) == "eval"
        }
        if args.training:
            controls = {}
            candidates = {
                int(v) for v in t[~used] if build.split_for(int(v)) == "train"
            }
            future_complete = {int(v) for v in t[(d["y"][:, 1:] >= 0).all(1)]}
            print("Complete future targets", len(candidates & future_complete))
    if len(candidates) != (834 if args.training else 3389):
        raise ValueError("Candidate count mismatch")
    index = {
        s.minute(r["issue_utc"]): r["provenance"]
        for r in s.csv_rows(args.coverage / "full-input-forecast-index.csv")
    }
    a = load_archive(args)
    extra_air = {
        s.minute(r["valid"]): r
        for p in sorted(args.stations.glob("airport-*.gz"))
        for r in s.csv_rows(p)
        if r["station"] == "LLBG"
    }
    report = []
    for t in sorted(candidates | controls.keys()):
        group = (
            "train"
            if args.training
            else "control"
            if t in controls
            else "focus"
            if t > max(controls)
            else "earlier"
        )
        flags, values = audit(a, t, index.get(t), extra_air)
        if t in controls:
            recorded = s.json_rows(b.verified(controls[t]))
            differences = [
                k
                for k in recorded.keys()
                - {"issue_utc", "radar", "radar_projection", "radar_observed_utc"}
                if k not in values or recorded[k] != values[k]
            ]
            if flags["missing"] or differences:
                raise ValueError((s.iso(t), flags, differences))
        report.append(
            dict(
                issue_utc=s.iso(t),
                group=group,
                clock=build.clock(t, args.raw) or "",
                indexed=int(t in index),
                folder=int(t in a.folders),
                **flags,
            )
        )
    recent = [s.minute(r["issue_utc"]) - start for r in report if not r["coast"]]
    print(
        "Coast gaps covered by history",
        sum(
            i >= 79 and i - 19 <= len(gauge) and (gauge[i - 79 : i - 19] >= 0).all()
            for i in recent
        ),
    )
    if args.training:
        print(
            "Complete inputs with future targets",
            sum(
                not r["missing"] and s.minute(r["issue_utc"]) in future_complete
                for r in report
            ),
        )
        replay_training(args, a, report)
    else:
        recovery_report(report, a, extra_air)
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(report[0]))
        writer.writeheader()
        writer.writerows(report)
    for group in (
        ("train",) if args.training else ("control", "earlier", "focus", "all")
    ):
        for gated in (False, True):
            rows = [
                r
                for r in report
                if (r["group"] == group or (group == "all" and r["group"] != "control"))
                and (not gated or r["clock"])
            ]
            print(
                group,
                gated,
                len(rows),
                {
                    k: sum(r[k] for r in rows)
                    for k in (*GATES, "airport_extra", "indexed", "folder")
                },
                Counter(r["missing"] for r in rows),
            )


def replay_training(args, archive, report):
    # The current archive adds IMS scans absent from the original sampling index.
    # Validate their bytes and keep this replay outside the benchmark manifest.
    accepted = [s.minute(r["issue_utc"]) for r in report if not r["missing"]]
    with np.load(args.history) as d, TemporaryDirectory(dir=args.output.parent) as tmp:
        scans, cuts, digests = d["scan_time"], d["scan_start"], d["scan_sha256"]
        issues, labels, origins = d["issue"], d["y"], d["scan_origin"]
        blob = d["scan_png"]
        dates = {t - age for t in accepted for age in s.OFFSETS}
        for stamp in dates:
            i = int(np.searchsorted(scans, stamp * 60))
            if scans[i] != stamp * 60:
                raise ValueError("Missing historical radar")
            digest = digests[i].decode()
            path = Path(tmp) / (digest + ".png")
            path.write_bytes(blob[cuts[i] : cuts[i + 1]].tobytes())
            if checksum(path) != digest:
                raise ValueError("Historical radar digest mismatch")
            archive.images[s.scan_stamp(stamp)] = path
        print(
            "Historical scans",
            len(dates),
            Counter(
                origins[np.searchsorted(scans, np.array(sorted(dates)) * 60)].tolist()
            ),
        )

        def ref(path, brightness=False):
            return (
                infrared(path)
                if brightness
                else ("images/" + checksum(path) + ".png", None)
            )

        for t in accepted:
            source = (
                "extended_month" if t in archive.extended_reports else "research_panel"
            )
            key = int(np.searchsorted(issues, t * 60))
            y = [build.target_label(archive.readings, t, h) for h in s.LEADS]
            if issues[key] != t * 60 or y != (labels[key, 1:] > 0).astype(int).tolist():
                raise ValueError("Mismatched training outcomes")
            complete = all(
                t + h + k in archive.readings for h in s.LEADS for k in range(-4, 6)
            )
            try:
                snap = archive.snapshot(t, source, ref)[0]
            except ValueError as exc:
                if not str(exc).startswith(("Unsupported scan", "Missing projection")):
                    raise
                print(s.iso(t), source, y, complete, str(exc))
            else:
                print(
                    s.iso(t), source, y, complete, "snapshot", len(build.encode(snap))
                )


def recovery_report(report, a, extra_air):
    isolated = [r for r in report if r["clock"] and r["missing"] == "airport"]
    absent, unresolved = Counter(), Counter()
    for row in isolated:
        t = s.minute(row["issue_utc"])
        obs = a.panel_air[s.index(t - 20)]
        if not (
            np.isfinite(obs[[0, 1, 2, -1]]).all()
            and np.isnan(obs[3])
            and 0 <= obs[-1] <= 100
        ):
            raise ValueError("Isolated airport gap is not confined to the weather code")
        at = t - 20 - int(obs[-1])
        if at in a.air and a.air[at].get("metar"):
            unresolved[at] += 1
        else:
            absent[at] += 1
        if row["group"] == "focus":
            print("Focus report", s.iso(at), extra_air[at]["wxcodes"])
    print("No raw METAR", len(absent), sum(absent.values()))
    print("Unresolved from raw METAR", len(unresolved), sum(unresolved.values()))
    for kind in ("infrared", "sounding"):
        gaps = set()
        for row in report:
            if row["clock"] and row["missing"] == kind:
                t = s.minute(row["issue_utc"])
                if kind == "infrared":
                    stamp = (t - 30) // 30 * 30
                    gaps.update(m for m in (stamp - 30, stamp) if m not in a.ir)
                else:
                    gaps.add((t - 210) // 720 * 720)
        print(kind, [s.iso(m) for m in sorted(gaps)])


if __name__ == "__main__":
    main()
