"""Build one local forecast and send its public projection. Jetson Python 3.6."""

import argparse
import fcntl
import hashlib
import json
import logging
import os
import sys
import tempfile
import time
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from predictor import CHAMPION, station_input, unique_keys, validate_snapshot

logger = logging.getLogger(__name__)

GRID_FIELDS = ("west", "east", "north", "south", "image_size", "width", "height", "x0", "y0")


def project(snapshot):
    validate_snapshot(snapshot)
    result = {k: snapshot[k] for k in ("model", "issue_time", "scan_time", "coast_cell", "intermediate")}
    result["grid"] = {k: snapshot["grid"][k] for k in GRID_FIELDS}
    result["leads"] = [
        {k: row[k] for k in ("minutes", "wet_probability", "wet_shares")}
        for row in snapshot["leads"]
    ]
    return result


def write_atomic(path, value):
    with tempfile.NamedTemporaryFile(dir=str(path.parent), delete=False) as stream:
        try:
            stream.write(json.dumps(value, allow_nan=False, separators=(",", ":")).encode())
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(stream.name, str(path))
        finally:
            if os.path.exists(stream.name):
                os.unlink(stream.name)


def read_optional(path):
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        return None
    data = json.loads(raw, object_pairs_hook=unique_keys)
    if not isinstance(data, dict):
        raise TypeError("Expected forecast object")
    return data


def build(data, now):
    path = data / "champion.json"
    previous = read_optional(path)
    if previous is not None:
        validate_snapshot(previous)
        if previous["published_at"] > now:
            raise ValueError("Stored forecast is ahead of the clock")
        if now - previous["issue_time"] >= 1800:
            previous = None
    grid = read_optional(data / "grid.json")
    if grid is None:
        raise FileNotFoundError("Missing regional input")
    issue = grid["issue_time"]
    if previous is not None and previous["issue_time"] >= issue:
        return previous
    if now - issue >= 300:
        logger.warning("Regional input missed publication deadline for %s", issue)
        return previous
    packet = read_optional(data / "coast.json")
    coast = station_input(packet, now)
    if packet is not None and coast is None:
        logger.warning("Missing auxiliary cache for Coast issue %s", packet["issue_time"])
    if coast is None or coast["issue_time"] != issue:
        # Let independent producers finish before committing to an immutable radar-only issue.
        if now - issue < 120:
            return previous
        logger.warning("No matching Coast input for %s", issue)
    snapshot = CHAMPION.predict(grid, coast, now)
    validate_snapshot(snapshot)
    write_atomic(path, snapshot)
    return snapshot


def scheduled_build(data):
    now = int(time.time())
    slot = now - now % 300
    # A grid produced after the last cron tick is still valid until the slot ends.
    if now - slot >= 240:
        for _ in range(6):
            grid = read_optional(data / "grid.json")
            if (grid is not None and grid["issue_time"] >= slot) or now >= slot + 294:
                break
            time.sleep(min(9, slot + 294 - now))
            now = int(time.time())
    return build(data, now)


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError("Unexpected redirect from publish endpoint")


def publish(snapshot, state, origin, key):
    product = project(snapshot)
    body = json.dumps(product, allow_nan=False, separators=(",", ":")).encode()
    receipt = {"issue": product["issue_time"], "digest": hashlib.sha256(body).hexdigest()}
    path = state / "champion.receipt"
    previous = read_optional(path)
    if previous is not None:
        if previous == receipt:
            return
        if previous["issue"] >= receipt["issue"]:
            raise ValueError("Conflicting or older champion issue")
    request = Request(
        origin + "/publish/champion",
        method="PUT",
        data=body,
        headers={
            "Authorization": "Bearer " + key,
            "Content-Type": "application/json",
            "User-Agent": "Tel-Aviv-Radar-Publisher/1",
        },
    )
    with build_opener(NoRedirect()).open(request, timeout=20) as response:
        if response.status != 204:
            raise ValueError(f"Unexpected publish response: {response.status}")
    write_atomic(path, receipt)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    args = parser.parse_args()
    with (args.state / "publish.lock").open("a") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        snapshot = scheduled_build(args.data)
        if snapshot is None:
            return
        origin = (args.state / "origin").read_text().strip().rstrip("/")
        url = urlsplit(origin)
        if (
            url.scheme != "https"
            or not url.hostname
            or url.path
            or url.query
            or url.fragment
            or url.username
        ):
            raise ValueError("Expected an HTTPS publish origin")
        key = (args.state / "publish-key").read_text().strip()
        if len(key) < 32:
            raise ValueError("Missing publisher credential")
        publish(snapshot, args.state, origin, key)


if __name__ == "__main__":
    main()
