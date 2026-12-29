"""Rebuild the exact Coast submission and later receipt-timed decision archive."""

import argparse
import base64
import csv
import gzip
import hashlib
import io
import itertools
import json
import sys
from collections import Counter
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path

import coast_spatial as spatial
import numpy as np

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent / "coast-benchmark"
sys.path.insert(0, str(BENCH))
from panel59 import live
from binary_replay import load_archive, prepare
from rain_target import observed
from run_output import run_output
from score import LEADS, Scorer, checksum, read_values

from live59 import latest_sequence
from challenger import FIT_SHA256, MODEL, forecast, load_fit


def submission(dataset, panel, path):
    scorer = Scorer(dataset)
    reference = read_values(scorer.benchmark.verified("incumbent.csv.gz"), "p_rain")
    with np.load(panel) as data, path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["issue_utc", "lead_min", "p_rain"])
        test = data["split"] == "eval"
        for minute, patch, velocity in zip(
            data["issue"][test],
            data["patches"][test],
            data["velocity"][test],
            strict=True,
        ):
            stamp = datetime.fromtimestamp(int(minute) * 60, UTC).strftime(
                "%Y-%m-%dT%H:%M:%SZ"
            )
            base = [reference[stamp, h] for h in LEADS]
            p = spatial.predict(base, patch, velocity)
            writer.writerows((stamp, h, v) for h, v in zip(LEADS, p, strict=True))
    return scorer.result(path)


def verify_record(issue, record, base, fit):
    meta = record["phase51"]
    if (
        meta["input_as_of"] != issue
        or meta["fit_sha256"] != FIT_SHA256
        or any(r["received"] > issue for r in meta["input_revisions"])
        or record["archived_at"] >= issue + 600
    ):
        raise ValueError(f"Invalid Phase 51 metadata at {issue}")
    expected = forecast(meta["packet"], meta["active"], fit, full_strength=True)
    for h, row, p in zip(LEADS, record["leads"], base, strict=True):
        if (
            row["model"] != MODEL
            or row["lead_minutes"] != h
            or row["wet_probability"] != p
            or not np.isclose(expected[str(h)], p, atol=1e-12, rtol=0)
        ):
            raise ValueError(f"Phase 51 mismatch at {issue} +{h}")


def replay(source, data):
    live.cv2.setNumThreads(1)
    fit = load_fit()

    @lru_cache(maxsize=10)
    def frame(digest):
        raw = base64.b64decode(data["images"][digest], validate=True)
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError("Radar image checksum mismatch")
        return live.image_fields(io.BytesIO(raw))

    if source["model"] != MODEL or source["leads"] != list(LEADS):
        raise ValueError("Unexpected base model or horizons")
    strict, delayed, audit = [], [], []
    for issue, base in source["issues"]:
        verify_record(issue, data["issued"][str(issue)], base, fit)
        extra, scans = latest_sequence(data["radar"], issue)
        if scans:
            patches, velocity = spatial.project_frames(
                [frame(digest) for digest in scans], extra
            )
            result = spatial.predict(base, patches, velocity).tolist()
        else:
            result = base
        strict.append([issue, result if extra == 0 else base])
        delayed.append([issue, result])
        audit.append([issue, None if extra < 0 else 10 + 5 * extra])
    return strict, delayed, audit


def diagnostics(source, variants):
    gauge = dict(source["minutes"])
    wet = [t for t, mm in sorted(gauge.items()) if mm > 0]
    starts = [wet[0]] + [
        v
        for t, v in itertools.pairwise(wet)
        if v - t > 21600 or any(k not in gauge for k in range(t + 60, v, 60))
    ]
    results = {}
    for name, issues in variants.items():
        loss = {h: [] for h in LEADS}
        storms = {str(t): [] for t in starts}
        for (issue, values), (original, base) in zip(
            issues, source["issues"], strict=True
        ):
            if issue != original:
                raise ValueError("Different issue schedules")
            for h, p, q in zip(LEADS, values, base, strict=True):
                target = issue + h * 60
                label = observed(gauge, target, unit=60)
                if label is None:
                    continue
                y = label > 0
                loss[h].append((p - y) ** 2)
                if y:
                    start = max(t for t in starts if t <= target + 120)
                    storms[str(start)].append((p - y) ** 2 - (q - y) ** 2)
        by_lead = [float(np.mean(v)) for v in loss.values()]
        results[name] = {
            "leads": by_lead,
            "mean": float(np.mean(by_lead)),
            "pairs": [len(v) for v in loss.values()],
            "wet_change_by_storm": {
                k: [len(v), float(np.mean(v))] for k, v in storms.items() if v
            },
        }
    return results


def write(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def run(dataset, panel, private, destination):
    capture = BENCH / "decisions-20261217"
    source_path = capture / "coast.json.gz"
    source = load_archive(source_path)
    previous = json.loads((capture / "coast.json").read_bytes())
    if prepare(dataset, source_path) != previous:
        raise ValueError("Could not reproduce the Phase 51 release decision")
    with run_output(destination) as out:
        csv_path = out / "predictions.csv"
        score, verdict = submission(dataset, panel, csv_path)
        print(verdict, flush=True)
        if score >= previous["incumbent_brier"]:
            raise ValueError("No improvement over the incumbent")
        strict, delayed, audit = replay(source, load_archive(private))
        variants = {"phase51": source["issues"], "strict": strict, "older": delayed}
        summary = diagnostics(source, variants)
        summary["latest_age_minutes"] = dict(Counter(str(age) for _, age in audit))
        write(out / "availability.json", audit)
        write(out / "comparison.json", summary)
        path = out / "coast.json.gz"
        payload = dict(
            source,
            issues=delayed,
            model=spatial.MODEL,
            benchmark_sha256=checksum(csv_path),
        )
        path.write_bytes(
            gzip.compress(
                json.dumps(payload, allow_nan=False, separators=(",", ":")).encode(),
                mtime=0,
            )
        )
        write(out / "coast.json", prepare(dataset, path, csv_path))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "panel", "private", "destination"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(args.dataset, args.panel, args.private, args.destination)
