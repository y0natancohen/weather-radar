"""Audit the private 18 December capture. All input clocks are UTC, in seconds."""

import csv
from collections import Counter
from datetime import UTC, datetime
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "serving"))
import grid
import mobile
from source_health import percentile

MANIFEST = "c4b56a1473e80191b144e790fe3948447c19851d398dd9717100aa6b890919fe"


def epoch(clock):
    return int(datetime.fromisoformat("2026-12-18T" + clock + "+00:00").timestamp())


def utc(t):
    return datetime.fromtimestamp(t, UTC).strftime("%H:%M:%S")


SLOTS = range(epoch("09:50"), epoch("11:00"), 300)


def scans(issue):
    slot = datetime.fromtimestamp(issue, UTC)
    return [int(t.timestamp()) for t, _ in grid.live.frame_schedule(slot)]


def youngest_minutes(issue, received):
    for extra in range(0, 901, 300):
        if all(t in received and received[t] <= issue for t in scans(issue - extra)):
            return 10 + extra // 60
    return None


def load_capture(folder):
    manifest = (folder / "SHA256SUMS").read_bytes()
    if sha256(manifest).hexdigest() != MANIFEST:
        raise ValueError("Expected the original 18 December manifest")
    for row in manifest.decode().splitlines():
        digest, name = row.split()
        if sha256((folder / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Checksum mismatch for {name}")

    capture = json.loads((folder / "selected.json").read_bytes())
    for name, key in (("archive.csv", "issues"), ("scan-receipts.csv", "scans")):
        with (folder / name).open() as stream:
            reader = csv.reader(stream)
            next(reader)
            if list(reader) != [list(map(str, row)) for row in capture[key]]:
                raise ValueError(f"Inconsistent export in {name}")

    traces = (folder / "full-traces.log").read_text()
    for service in ("coast-client", "grid", "sources", "release", "receipt-capture", "public"):
        log = capture[service]
        heading = f"{service} | {log['lines']} journal entries before filtering\n"
        section = traces.split(heading)[1].split("=" * 74)[0]
        body = [s for s in section.splitlines() if s.strip() and not s.startswith("--- ")]
        if body != [s for _, s in log["hits"] if s.strip()]:
            raise ValueError(f"Inconsistent trace for {service}")
    return capture


def attempts(capture, issue):
    def messages(service):
        for time, line in capture[service]["hits"]:
            if issue <= epoch(time) < issue + 300:
                yield time, line

    source = None
    coast = []
    for time, line in messages("coast-client"):
        if line.endswith("in station_rows"):
            source = "station"
        elif "live_gauge.py" in line:
            source = "gauge"
        elif line.endswith("in radar_frame"):
            source = "radar"
        if line.endswith("ConnectionError: curl transport failure 28"):
            if source is None:
                raise ValueError("Unknown transport failure source")
            if source != "radar":
                coast.append((time, source, "timeout"))
            source = None
        elif "serving.collect_sources.DataUnavailable:" in line:
            stamp = int(re.search(r"\d{10}", line)[0])
            if stamp not in scans(issue):
                raise ValueError("Radar failure outside current slot")
            if "transport" in line:
                reason = "timeout"
            elif "HTTP 404" in line:
                reason = "404"
            elif "UnsupportedFrame, bytes=951" in line:
                reason = "unsupported"
            else:
                raise ValueError("Unexpected Coast radar error")
            coast.append((time, utc(stamp), reason))

    grid_events = []
    for time, line in messages("grid"):
        if line.startswith("WARNING:root:IMS radar unavailable"):
            candidate = datetime.fromisoformat(line.split(" for ")[1].split(": ")[0])
            stamp = int(re.search(r"\d{10}", line)[0])
            if "retry due" in line:
                outcome = "retry_due"
            elif "transport failure" in line:
                outcome = "transport"
            else:
                raise ValueError("Unexpected grid error")
            grid_events.append((time, utc(candidate.timestamp()), utc(stamp), outcome))
        elif line.startswith("live_inputs.RadarUnavailable:"):
            grid_events.append((time, "exhausted"))
        elif line.startswith("2026-12-18T"):
            grid_events.append((time, "returned", utc(datetime.fromisoformat(line).timestamp())))
    return dict(coast_errors=coast, grid_events=grid_events)


def visibility(published, expiry):
    # Sample integer clock seconds only after the first known snapshot.
    states = Counter()
    for issue, start in published.items():
        end = min((p for p in published.values() if p > start), default=SLOTS.stop)
        for t in range(start, end):
            age = t - issue
            state = "expired" if age >= expiry else "delayed" if age > mobile.FRESH_SECONDS else "fresh"
            states[state] += 1
    return states


def audit(folder):
    capture = load_capture(folder)
    receipts = {stamp: epoch(time) for stamp, _, time, _ in capture["scans"]}
    products = {issue: {} for issue in SLOTS}
    for product, clock, pub, archived, model in capture["issues"]:
        key = product.removeprefix("production_")
        products[epoch(clock)][key] = dict(published=pub, archived=archived, model=model)
    for product in ("grid", "coast", "champion"):
        seen = {json.loads(line)[product] for _, line in capture["receipt-capture"]["hits"]}
        if seen.intersection(SLOTS) != {i for i in SLOTS if product in products[i]}:
            raise ValueError(f"Inconsistent archive for {product}")

    published = {i: epoch(v["champion"]["published"]) for i, v in products.items() if "champion" in v}
    rows = []
    with (folder / "issue-matrix.csv").open() as stream:
        matrix = csv.reader(stream)
        next(matrix)
        for issue, row in zip(SLOTS, matrix, strict=True):
            quartet = scans(issue)
            missing = [utc(t) for t in quartet if t not in receipts]
            if row != [utc(issue), *map(utc, quartet), ",".join(missing), str(int(len(products[issue]) == 3))]:
                raise ValueError(f"Inconsistent issue matrix at {utc(issue)}")
            prior = max((i for i, t in published.items() if t <= issue), default=None)
            common = [h for h in grid.LIVE_HORIZONS
                      if prior is not None and h + (issue - prior) // 60 in grid.LIVE_HORIZONS]
            rows.append(dict(issue=utc(issue), products=products[issue], upload_receipt=None,
                             prior=utc(prior) if prior is not None else None, same_target_leads=common,
                             collector={utc(t): utc(receipts[t]) if t in receipts else None for t in quartet},
                             youngest_minutes=youngest_minutes(issue, receipts), **attempts(capture, issue)))

    delays = [time - i for i, time in published.items()]
    return dict(slots=rows, publication_seconds=[percentile(delays, p) for p in (.5, .95, .99)],
                regional_seconds=visibility(published, mobile.MAX_AGE_SECONDS),
                fused_seconds=visibility(published, mobile.COAST_MAX_AGE_SECONDS))


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), indent=2))
