"""Outcome-independent hourly recheck of frozen point probabilities on the two confirmation winters."""

import csv
import gzip
import json
import subprocess
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from judge_point import (
    DATES,
    HERE,
    HORIZONS,
    MIN,
    ZONE,
    block_stats,
    gain_intervals,
    summarize,
)
from observations import load_minutes
from predictors import COLUMNS, FMT, input_stamps, one
from tournament import predict
import round2_collect as archive

CACHE = HERE / "cache/calendar"
SPLITS = ("february", "november")


def calendar(split):
    a, b = [datetime.fromisoformat(s) for s in DATES[split]]
    at = a + timedelta(hours=1)
    scans = []
    while at + 70 * MIN < b:
        k = at.strftime(FMT)
        if len(input_stamps(k)) != 4:
            raise ValueError(f"Ambiguous input time at {k}")
        scans.append(k)
        at += timedelta(hours=1)
    return scans


def retrieve(keys):
    command = [
        "curl",
        "-s",
        "--parallel",
        "--parallel-max",
        "3",
        "--max-time",
        "15",
        "-w",
        "%{stderr}%{filename_effective} %{http_code} %{exitcode}\\n",
    ]
    remote = set()
    for key in keys:
        path = CACHE / (key + ".png")
        if path.exists():
            yield key, archive.validate(key, path)
        else:
            remote.add(key)
            command.extend(
                ["-o", str(path.with_suffix(".part")), archive.BASE + key + "_0.png"]
            )
    if not remote:
        return
    with subprocess.Popen(
        command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True
    ) as child:
        try:
            for line in child.stderr:
                path, status, code = line.strip().rsplit(" ", 2)
                temp = Path(path)
                key = temp.stem
                remote.remove(key)
                if status in ("403", "429"):
                    child.terminate()
                if status == "200" and code == "0":
                    yield key, archive.validate(key, temp)
                else:
                    temp.unlink(missing_ok=True)
                    yield (
                        key,
                        {
                            "status": status if status != "200" else "transfer-error",
                            "curl_exit": int(code),
                        },
                    )
                if status in ("403", "429"):
                    return
        finally:
            if child.poll() is None and remote:
                child.terminate()
    if remote:
        raise RuntimeError(f"Unreported radar transfer results: {len(remote)}")


def fetch():
    CACHE.mkdir(parents=True, exist_ok=True)
    archive.ROOT = CACHE
    scans = {n: calendar(n) for n in SPLITS}
    needed = sorted(
        {i for origins in scans.values() for t in origins for i in input_stamps(t)}
    )
    files = {}
    wanted = set(needed)
    for p in HERE.parents[1].rglob("*.png"):
        if p.stem in wanted and p.parent != CACHE and p.is_file():
            files.setdefault(p.stem, p.resolve())
    for k, p in files.items():
        dest = CACHE / (k + ".png")
        if not dest.exists():
            dest.symlink_to(p)
    progress = CACHE / "transfers.jsonl"
    memo = {}
    for directory in [
        HERE / "cache/radar",
        HERE / "cache/replication",
        HERE.parent / "cache/round2-blind",
        HERE.parent / "03-coverage/cache",
        HERE.parent / "04-coverage/cache",
        HERE.parent / "04-coverage/fallback/cache",
        HERE.parent / "05-sequence/archive/cache",
    ]:
        old = directory / "transfers.jsonl"
        if not old.exists():
            continue
        for line in old.read_text().splitlines():
            record = json.loads(line)
            k, result = (
                (record["frame"], record["result"])
                if isinstance(record, dict)
                else record
            )
            if k not in wanted:
                continue
            exists = (CACHE / (k + ".png")).is_file()
            if (not exists and result["status"] in ("404", "unsupported")) or (
                exists and result["status"] == "ok"
            ):
                memo[k] = result
    if progress.exists():
        memo.update(json.loads(row) for row in progress.read_text().splitlines())
    if any(r["status"] in ("403", "429") for r in memo.values()):
        raise RuntimeError("IMS previously declined requests")
    print(
        "Calendar",
        {k: len(v) for k, v in scans.items()},
        "required frames",
        len(needed),
        "local",
        len(files),
        "previously checked",
        len(memo),
        flush=True,
    )
    with progress.open("a", buffering=1) as log:
        for attempt in range(3):
            pending = [
                k
                for origins in scans.values()
                for t in origins
                if all(
                    memo.get(n, {}).get("status") not in ("404", "unsupported")
                    for n in input_stamps(t)
                )
                for k in input_stamps(t)
                if k not in memo or memo[k]["status"] != "ok"
            ]
            for i in range(0, len(pending), 120):
                for k, result in retrieve(pending[i : i + 120]):
                    memo[k] = result
                    print(json.dumps([k, result]), file=log)
                    if result["status"] in ("403", "429"):
                        raise RuntimeError(f"IMS refused request ({result['status']})")
    manifest = {
        s: [
            t
            for t in scans[s]
            if all(memo.get(k, {}).get("status") == "ok" for k in input_stamps(t))
        ]
        for s in SPLITS
    }
    (CACHE / "supported.json").write_text(json.dumps(manifest))
    print("Supported", {k: len(v) for k, v in manifest.items()}, flush=True)


if __name__ == "__main__" and sys.argv[1:] == ["fetch"]:
    fetch()


def score():
    accepted = json.loads((CACHE / "supported.json").read_text())
    supported = {s for group in accepted.values() for s in group}
    known = {}
    for split in SPLITS:
        with gzip.open(HERE / (split + "-features.csv.gz"), "rt") as f:
            for r in csv.DictReader(f):
                if r["scan"] in supported:
                    known[(r["scan"], int(r["scan_lead"]))] = (
                        float(r["live"]),
                        float(r["growth"]),
                    )
    pending = sorted(s for s in supported if (s, 25) not in known)
    jobs = [
        (s, [CACHE / (k + ".png") for k in input_stamps(s)], "hourly") for s in pending
    ]
    out_path = CACHE / "hourly-features.csv"
    if out_path.exists():
        with out_path.open() as f:
            for r in csv.DictReader(f):
                known[r["scan"], int(r["scan_lead"])] = (
                    float(r["live"]),
                    float(r["growth"]),
                )
    jobs = [j for j in jobs if (j[0], 25) not in known]
    with ProcessPoolExecutor(4) as pool, out_path.open("a", buffering=1) as f:
        writer = csv.writer(f)
        if f.tell() == 0:
            writer.writerow(["scan", "scan_lead", "live", "growth"])
        for status, field_rows in pool.map(one, jobs, chunksize=8):
            if status != "ok":
                raise ValueError(
                    f"Supported radar could not produce prediction: {status}"
                )
            for field in field_rows:
                row = dict(zip(COLUMNS, field, strict=True))
                writer.writerow(
                    [row["scan"], row["scan_lead"], row["live"], row["growth"]]
                )
                known[row["scan"], row["scan_lead"]] = (
                    float(row["live"]),
                    float(row["growth"]),
                )
    print("Scored", len(jobs), "new radar origins", flush=True)
    lock = json.loads((HERE / "lock.json").read_text())
    obs = load_minutes(extra_dir=HERE / "cache/gauge")
    allorig = {}
    with gzip.open(HERE / "predictions.csv.gz", "rt") as f:
        for r in csv.DictReader(f):
            if int(r["age"]) == 10 and r["split"] in SPLITS and r["scan"] in supported:
                allorig[(r["scan"], int(r["horizon"]), r["model"])] = float(r["p"])
    scores = {}
    parts = {}
    matched = 0
    for split in SPLITS:
        group = {}
        scans = calendar(split)
        for h in HORIZONS:
            rows = []
            cov = Counter()
            for scan in scans:
                lead = 10 + h
                at = datetime.strptime(scan, FMT).replace(tzinfo=ZONE)
                target = at + lead * MIN
                cov["scheduled"] += 1
                radar = scan in supported
                cov["supported_inputs"] += radar
                if target not in obs:
                    continue
                cov["gauge_available"] += 1
                y = int(obs[target] > 0)
                label = "wet" if y else "dry"
                cov["gauge_" + label] += 1
                if not radar:
                    continue
                live, growth = known[scan, lead]
                cov["scored_" + label] += 1
                rows.append(
                    dict(
                        scan=scan,
                        lead=lead,
                        horizon=h,
                        age=10,
                        features={"live": live, "growth": growth},
                        y=y,
                        target=target,
                    )
                )
            predictions = {
                n: predict(rows, lock[n])
                for n in ("reference", "climatology", "finalist")
            }
            items = []
            for i, r in enumerate(rows):
                for n, p in predictions.items():
                    original = allorig.get((r["scan"], h, n))
                    if original is not None:
                        if not np.isclose(p[i], original, atol=1e-7, rtol=1e-7):
                            raise ValueError(
                                f"Replay diverged from previous score for {r['scan']}, {h}, {n}"
                            )
                        matched += 1
                onset = bool(
                    r["y"]
                    and all(obs.get(r["target"] - j * MIN) == 0 for j in range(1, 31))
                )
                items.append(
                    (
                        r["target"].date(),
                        r["y"],
                        1,
                        onset,
                        *[p[i] for p in predictions.values()],
                    )
                )
            parts[split, h] = items
            s, cal = summarize(items)
            group[str(h)] = dict(
                coverage=dict(cov),
                summary=s,
                reliability=cal,
                gains=gain_intervals([block_stats(items, split)]),
            )
        scores[split] = group
    pooled = {}
    for h in HORIZONS:
        v, b = summarize(parts["february", h] + parts["november", h])
        pooled[str(h)] = dict(
            summary=v,
            reliability=b,
            gains=gain_intervals([block_stats(parts[n, h], n) for n in SPLITS]),
        )
    scores["pooled"] = pooled
    result = dict(
        matched_forecasts=matched,
        model=lock["winner"],
        schedule="hourly calendar scans at :00 from both original confirmation panels, primary age 10 minutes",
        scores=scores,
    )
    (HERE / "calendar-audit.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    lines = [
        "# Hourly calendar audit",
        "",
        "Every scheduled hourly scan had the same inclusion rule. A +15-minute forecast at a simulated issue time of 10 minutes after the scan verifies against the single gauge minute ending 25 minutes after the scan. Each usable forecast has weight one. These dates overlap the original confirmation study; the change of sampling design checks generalization across times within those storms. The block intervals resample two-day blocks within each period.",
        "",
        "| Panel | Horizon | Scheduled | Numeric gauge labels | Usable wet / all wet | Usable dry / all dry | Wet dates scored | Reference Brier | Growth Brier | Relative skill | 95% interval for Brier gain |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for split in (*SPLITS, "pooled"):
        for h in HORIZONS:
            v = scores[split][str(h)]
            g = v["gains"]["reference"]
            s = v["summary"]
            lo, hi = g["ci"]
            cov = Counter()
            for n in SPLITS if split == "pooled" else (split,):
                cov.update(scores[n][str(h)]["coverage"])
            lines.append(
                f"| {split} | +{h} | {cov['scheduled']} | {cov['gauge_available']} | {cov['scored_wet']} / {cov['gauge_wet']} | {cov['scored_dry']} / {cov['gauge_dry']} | {s['wet_days']} | {s['models']['reference']['brier']:.6f} | {s['models']['finalist']['brier']:.6f} | {g['brier_skill']:+.1%} | {lo:+.6f} to {hi:+.6f} |"
            )
    lines += [
        "",
        f"{matched:,} forecast values shared with the earlier sampled replay matched to numerical precision. Full NLL scores, calibration, paired intervals, and the results at the fixed alert cutoff are in [calendar-audit.json](calendar-audit.json).",
    ]
    (HERE / "calendar-audit.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__" and sys.argv[1:] == ["score"]:
    score()
