"""Outcome-stratified replay with known inclusion probabilities and immutable split dates."""

import hashlib
import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from observations import load_minutes

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
ROOT = RESEARCH.parent
TZ = ZoneInfo("Asia/Jerusalem")
MIN = timedelta(minutes=1)
PERIODS = {
    "train_old": ("2024-11-10", "2025-01-05"),
    "train": ("2025-11-24", "2025-12-22"),
    "selection": ("2025-12-22", "2026-01-19"),
    "february": ("2026-02-01", "2026-03-01"),
    "november": ("2026-11-23", "2026-12-07"),
}
HORIZONS = (5, 10, 15, 30, 60)
AGES = (5, 10)
LEADS = sorted({a + h for a in AGES for h in HORIZONS})


def write_design():
    minutes = load_minutes(extra_dir=HERE / "cache/gauge")
    for split, (a, b) in PERIODS.items():
        start, end = [
            datetime.fromisoformat(v).replace(tzinfo=TZ).astimezone(UTC) for v in (a, b)
        ]
        t = start + 15 * MIN
        inside = [d for d in minutes if start <= d < end]
        if (
            not inside
            or min(inside) > start + timedelta(hours=1)
            or max(inside) < end - timedelta(hours=1)
        ):
            raise RuntimeError(
                f"Gauge archive incomplete for {split}; finish download_minute.py before freezing"
            )
        rows = {}
        counts = {"eligible": 0, "wet_stratum": 0, "missing": 0, "dry_sample": 0}
        while t + max(LEADS) * MIN < end:
            stamp = t.astimezone(TZ).strftime("%Y%m%d%H%M")
            labels = [minutes.get(t + k * MIN) for k in LEADS]
            if None in labels:
                counts["missing"] += 1
            else:
                counts["eligible"] += 1
                wet = any(labels)
                sample = (
                    int.from_bytes(
                        hashlib.sha256(("point-v1/" + stamp).encode()).digest(), "big"
                    )
                    * 30
                    < 2**256
                )
                counts["wet_stratum"] += wet
                if wet or sample:
                    rows[stamp] = 1 if wet else 30
                    counts["dry_sample"] += not wet
            t += 5 * MIN
        (HERE / (split + "-design.json")).write_text(
            json.dumps({"weights": rows, "counts": counts})
        )
        (HERE / (split + "-origins.json")).write_text(json.dumps(list(rows)))
        print(split, counts, len(rows), flush=True)


def fetch():
    sys.path.insert(0, str(RESEARCH))
    import round2_collect as archive

    cache = HERE / "cache/radar"
    archive.ROOT = cache
    known = {}
    for p in ROOT.rglob("*.png"):
        if p.stem.isdigit() and len(p.stem) == 12 and p.parent != cache:
            known[p.stem] = p.resolve()
    log = cache / "transfers.jsonl"
    memo = (
        dict(json.loads(s) for s in log.read_text().splitlines())
        if log.exists()
        else {}
    )
    for split in PERIODS:
        names = json.loads((HERE / (split + "-origins.json")).read_text())
        keys = sorted(
            {
                (datetime.strptime(k, "%Y%m%d%H%M") - j * MIN).strftime("%Y%m%d%H%M")
                for k in names
                for j in (0, 5, 10, 15)
            }
        )
        for k in keys:
            dest = cache / (k + ".png")
            if k in known and not dest.exists():
                dest.symlink_to(known[k])
        with log.open("a", buffering=1) as stream:
            for _ in range(3):
                pending = [
                    k
                    for k in keys
                    if k not in memo
                    or memo[k]["status"] not in ("ok", "404", "unsupported")
                ]
                for j in range(0, len(pending), 100):
                    for k, v in archive.transfer(pending[j : j + 100]):
                        memo[k] = v
                        print(json.dumps([k, v]), file=stream)
        valid = [
            s
            for s in names
            if all(
                memo[
                    (datetime.strptime(s, "%Y%m%d%H%M") - m * MIN).strftime(
                        "%Y%m%d%H%M"
                    )
                ]["status"]
                == "ok"
                for m in (0, 5, 10, 15)
            )
        ]
        (HERE / (split + "-supported.json")).write_text(json.dumps(valid))
        print(split, len(valid), "/", len(names), flush=True)


if __name__ == "__main__":
    write_design()
    fetch()
