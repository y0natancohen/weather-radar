"""Publish forecast-only snapshots from the Jetson. Compatible with Python 3.6."""
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from urllib.error import URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

GRID_FIELDS = ("west", "east", "north", "south", "image_size", "width", "height", "x0", "y0")


def probability(value):
    return type(value) in (float, int) and 0 <= value <= 1


def valid_shares(shares, grid):
    def distribution(values):
        return (isinstance(values, list) and len(values) == 4 and all(probability(s) for s in values)
                and math.isclose(sum(values), 1, abs_tol=1e-7))

    return distribution(shares) or (
        isinstance(shares, list) and len(shares) == grid["height"]
        and all(isinstance(line, list) and len(line) == grid["width"]
                and all(distribution(cell) for cell in line) for line in shares))


def project(kind, raw):
    issue = raw["issue_time"]
    if type(issue) is not int or issue <= 0 or issue % 300 or issue > time.time():
        raise ValueError("Invalid forecast issue time")
    result = {"issue_time": issue, "leads": []}
    known = {"coast": ("coast_phase51_full_strength", "coast_motion_25_v1"),
             "grid": ("regional_phase59", "regional_phase59_smooth")}
    if raw.get("model") in known[kind]:
        result["model"] = raw["model"]
    if kind == "coast":
        if raw["station"] != "coast" or [r["lead_minutes"] for r in raw["leads"]] != [15, 30, 60]:
            raise ValueError("Invalid Coast forecast")
        for row in raw["leads"]:
            if raw.get("model") == "coast_motion_25_v1" and row["model"] != raw["model"]:
                raise ValueError("Mixed Coast model revisions")
            if not probability(row["wet_probability"]):
                raise ValueError("Invalid Coast probability")
            result["leads"].append({k: row[k] for k in ("lead_minutes", "wet_probability")})
    else:
        grid = {k: raw["grid"][k] for k in GRID_FIELDS}
        if (raw["version"] != 1 or raw["scan_time"] != issue - 600 or
                [r["minutes"] for r in raw["leads"]] != [0, 15, 30, 60]):
            raise ValueError("Invalid grid issue or horizons")
        result.update(grid=grid, scan_time=raw["scan_time"])
        for row in raw["leads"]:
            wet = row["wet_probability"]
            shares = row["wet_shares"]
            if (len(wet) != grid["height"] or any(len(line) != grid["width"] for line in wet)
                    or not all(probability(p) for line in wet for p in line)
                    or not valid_shares(shares, grid)
                    or row["target_time"] != issue + 60 * row["minutes"]):
                raise ValueError("Invalid regional forecast")
            result["leads"].append({k: row[k] for k in ("minutes", "wet_probability", "wet_shares")})
    return result


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError("Unexpected redirect from publish endpoint")


def publish(kind, data, state, origin, key):
    product = project(kind, json.loads((data / (kind + ".json")).read_text()))
    body = json.dumps(product, allow_nan=False, separators=(",", ":")).encode()
    receipt = {"issue": product["issue_time"], "digest": hashlib.sha256(body).hexdigest()}
    path = state / (kind + ".receipt")
    if path.exists():
        previous = json.loads(path.read_text())
        if receipt == previous or previous["issue"] > receipt["issue"]:
            return
    request = Request(origin + "/publish/" + kind, method="PUT", data=body, headers={
        "Authorization": "Bearer " + key, "Content-Type": "application/json",
        "User-Agent": "Tel-Aviv-Radar-Publisher/1"
    })
    with build_opener(NoRedirect()).open(request, timeout=20) as response:
        if response.status != 204:
            raise ValueError("Unexpected publish response: {}".format(response.status))
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(receipt))
    os.replace(str(temporary), str(path))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    args = parser.parse_args()
    origin = (args.state / "origin").read_text().strip().rstrip("/")
    url = urlsplit(origin)
    if url.scheme != "https" or not url.hostname or url.path or url.query or url.fragment or url.username:
        raise ValueError("Expected an HTTPS publish origin")
    key = (args.state / "publish-key").read_text().strip()
    if len(key) < 32:
        raise ValueError("Missing publisher credential")
    failed = False
    with (args.state / "publish.lock").open("a") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        for kind in ("grid", "coast"):
            try:
                publish(kind, args.data, args.state, origin, key)
            except (OSError, ValueError, KeyError, TypeError, URLError) as exc:
                print("{} forecast publish failed: {}".format(kind, exc), file=sys.stderr)
                failed = True
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
