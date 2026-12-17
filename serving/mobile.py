"""Private mobile forecast web server. Python 3.6+; bind behind a private HTTPS proxy."""
import argparse
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import logging
import math
import os
import sqlite3
from pathlib import Path
from socketserver import ThreadingMixIn
from threading import Lock
import time
from urllib.parse import parse_qs, urlsplit

import history
import eyewitness
import reminders
from geometry import OVERLAY, radar_cell

from champion import CLASSES

DECISIONS = json.loads(Path(__file__).with_name("thresholds.json").read_bytes())


def decision(product, model, lead, probability):
    policy = DECISIONS[product]
    # Rolling updates can still expose a snapshot from the previous model.
    if model != policy["model"]:
        return {}
    threshold = policy["thresholds"][str(lead)]
    return dict(rain_threshold=threshold, rain_signal=probability >= threshold)


ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/observations.js": ("observations.js", "application/javascript; charset=utf-8"),
    "/sw.js": ("sw.js", "application/javascript; charset=utf-8"),
    "/manifest.webmanifest": ("manifest.webmanifest", "application/manifest+json"),
    "/icon-192.png": ("icon-192.png", "image/png"),
    "/icon-512.png": ("icon-512.png", "image/png"),
    "/bars.js": ("bars.js", "application/javascript; charset=utf-8"),
    "/app.js": ("app.js", "application/javascript; charset=utf-8"),
    "/replay": ("replay.html", "text/html; charset=utf-8"),
    "/replay.js": ("replay.js", "application/javascript; charset=utf-8"),
    "/replay.css": ("replay.css", "text/css; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
}
FRESH_SECONDS = 360
MAX_AGE_SECONDS = 1800
COAST_MAX_AGE_SECONDS = 900


class APIError(Exception):
    def __init__(self, status, code, message):
        super().__init__(message)
        self.status = status
        self.code = code


def coordinates(data):
    if not isinstance(data, dict) or set(data) != {"latitude", "longitude"}:
        raise APIError(400, "invalid_location", "Choose Home or send latitude and longitude.")
    lat, lon = data["latitude"], data["longitude"]
    if (type(lat) not in (float, int) or not -90 <= lat <= 90
            or type(lon) not in (float, int) or not -180 <= lon <= 180):
        raise APIError(400, "invalid_location", "Latitude or longitude is outside its valid range.")
    return lat, lon


def cell(grid, lat, lon):
    def mercator(latitude):
        return math.asinh(math.tan(math.radians(latitude)))

    west, east = grid["west"], grid["east"]
    north, south = grid["north"], grid["south"]
    if west <= lon < east and south < lat <= north:
        size = grid["image_size"]
        x = int((lon-west)/(east-west)*size) - grid["x0"]
        y = int((mercator(north)-mercator(lat))/(mercator(north)-mercator(south))*size) - grid["y0"]
        if 0 <= x < grid["width"] and 0 <= y < grid["height"]:
            return x, y
    raise APIError(422, "outside_coverage", "This location is outside the Tel Aviv forecast area.")


def utc(seconds):
    return datetime.fromtimestamp(seconds, timezone.utc).isoformat().replace("+00:00", "Z")


def forecast(snapshot, location, place, now):
    issue = snapshot["issue_time"]
    scan = snapshot["scan_time"]
    if snapshot["version"] != 1 or scan != issue-600 or issue % 300 or issue > now:
        raise ValueError("Unexpected snapshot version or clock")
    age = now - issue
    if age >= MAX_AGE_SECONDS:
        raise APIError(503, "unavailable", "Radar updates are delayed. Try again later.")
    x, y = cell(snapshot["grid"], *location)
    rows = []
    for row in snapshot["leads"]:
        lead = row["minutes"]
        shares = row["wet_shares"]
        if shares and isinstance(shares[0], list):
            shares = shares[y][x]
        wet = row["wet_probability"][y][x]
        if (row["target_time"] != issue+lead*60 or row["experimental"] is not (lead != 15)
                or len(shares) != 4 or not all(0 <= s <= 1 for s in shares)
                or not math.isclose(sum(shares), 1, abs_tol=1e-7) or not 0 <= wet <= 1):
            raise ValueError("Invalid forecast parameters")
        rows.append(dict(lead_minutes=lead, target_at=utc(row["target_time"]),
                         experimental=row["experimental"], probabilities=[1-wet]+[wet*s for s in shares],
                         **decision("grid", snapshot.get("model"), lead, wet)))
    if [r["lead_minutes"] for r in rows] != [0, 15, 30, 60]:
        raise ValueError("Incomplete forecast horizons")
    return dict(place=place, status="fresh" if age <= FRESH_SECONDS else "stale",
                issued_at=utc(issue), scan_at=utc(scan), classes=CLASSES, forecasts=rows)


def coast_forecast(path, now):
    try:
        data = json.loads(path.read_text())
    except FileNotFoundError:
        return None
    if not 0 <= now - data["issue_time"] < COAST_MAX_AGE_SECONDS:
        return None
    return coast_rows(data)


def coast_rows(data):
    issue = data["issue_time"]
    model = data["model"]
    leads = data["leads"]
    if (model not in ("coast_learned_eight_group_blend", "coast_phase51_full_strength", "coast_motion_25_v1")
            or data["station"] != "coast"
            or [r["lead_minutes"] for r in leads] != [15, 30, 60]
            or any(r["model"] != model or not 0 <= r["wet_probability"] <= 1 for r in leads)):
        raise ValueError("Invalid Coast forecast snapshot")
    return dict(station="coast", model=model, issued_at=utc(issue),
                forecasts=[dict(lead_minutes=r["lead_minutes"], target_at=utc(issue + 60*r["lead_minutes"]),
                                wet_probability=r["wet_probability"],
                                **decision("coast", model, r["lead_minutes"], r["wet_probability"]))
                           for r in leads])


class SnapshotFile:
    """Reuse the parsed grid across readers while the publisher serves the same file."""

    def __init__(self, path):
        self.path = path
        self.lock = Lock()
        self.identity = None
        self.data = None

    def read(self):
        with self.lock, self.path.open("rb") as stream:
            stat = os.fstat(stream.fileno())
            identity = (stat.st_ino, stat.st_mtime_ns, stat.st_size)
            if identity != self.identity:
                self.data = json.load(stream)
                self.identity = identity
            return self.data


def product_forecast(kind, source, location, place, now):
    result = dict(product=kind, status="unavailable", issued_at=None, published_at=None, forecasts=[])
    try:
        data = source.read()
        issue = data["issue_time"]
        published = data.get("published_at")  # Older publishers only recorded the issue time.
        if type(issue) is not int or issue % 300 or not 0 < issue <= now:
            raise ValueError("Invalid issue time")
        if published is not None and (type(published) not in (int, float) or not issue <= published <= now):
            raise ValueError("Invalid publication time")
        result["issued_at"] = utc(issue)
        result["published_at"] = utc(published) if published is not None else None
        expiry = MAX_AGE_SECONDS if kind == "grid" else COAST_MAX_AGE_SECONDS
        if now - issue >= expiry:
            return dict(result, reason="expired")
        if kind == "grid":
            values = forecast(data, location, place, now)
        else:
            values = coast_rows(data)
        result.update(values)
        result["status"] = "fresh" if now - issue <= FRESH_SECONDS else "delayed"
    except FileNotFoundError:
        result["reason"] = "missing"
    except APIError as exc:
        if exc.code != "outside_coverage":
            raise
        result["reason"] = exc.code
    except (OSError, ValueError, KeyError, IndexError, TypeError, OverflowError) as exc:
        logging.error("%s forecast unavailable (%s)", kind, type(exc).__name__)
        result.update(reason="invalid", issued_at=None, published_at=None)
    return result


def observation_response(result):
    # The status display needs the radar pixel. Precise positions belong in the private training export.
    for name in ("latest", "receipt"):
        if name in result and result[name] is not None:
            event = result[name]
            lat, lon = event.pop("latitude"), event.pop("longitude")
            pixel = None if lat is None else radar_cell(lat, lon)
            event["radar_cell"] = None if pixel is None else "{},{}".format(*pixel)
    return result


class Server(ThreadingMixIn, HTTPServer):
    daemon_threads = True
    request_queue_size = 32

    def __init__(self, port, snapshot, home, history_db=None):
        self.history_db = history_db or snapshot.with_name("history.sqlite3")
        self.observations_db = snapshot.with_name("observations.sqlite3")
        self.reminders_db = snapshot.with_name("reminders.sqlite3")
        eyewitness.initialize(self.observations_db)
        self.snapshot = snapshot
        self.products = {"grid": SnapshotFile(snapshot), "coast": SnapshotFile(snapshot.with_name("coast.json"))}
        self.home = home
        super().__init__(("127.0.0.1", port), Handler)


class Handler(BaseHTTPRequestHandler):
    timeout = 5

    def log_request(self, code="-", size="-"):
        # Do not persist request paths or phone positions in access logs.
        logging.debug("HTTP response %s", code)

    def reply(self, status, body, media):
        self.send_response(status)
        self.send_header("Content-Type", media)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Permissions-Policy", "geolocation=(self)")
        self.end_headers()
        self.wfile.write(body)

    def json_reply(self, status, data):
        self.reply(status, json.dumps(data, allow_nan=False).encode(), "application/json")

    def fail(self, exc):
        self.json_reply(exc.status, {"error":{"code":exc.code, "message":str(exc)}})

    def do_GET(self):
        url = urlsplit(self.path)
        if url.path == "/api/observation-grid":
            self.json_reply(200, OVERLAY)
            return
        if url.path in ("/api/observations/status", "/api/push/key"):
            self.annotation_request(url.path)
            return
        if url.path == "/api/history":
            params = parse_qs(url.query, keep_blank_values=True)
            if set(params) != {"start", "end"} or any(len(values) != 1 for values in params.values()):
                self.fail(APIError(400, "invalid_range", "Supply one start and end date in YYYY-MM-DD format."))
                return
            try:
                data = history.query(self.server.history_db, params["start"][0], params["end"][0])
            except history.InvalidRange as exc:
                self.fail(APIError(400, "invalid_range", str(exc)))
                return
            except (OSError, sqlite3.Error) as exc:
                logging.error("History archive unavailable: %s", exc)
                self.fail(APIError(503, "unavailable", "The replay archive is unavailable."))
                return
            self.json_reply(200, data)
            return
        if url.path not in ASSETS:
            self.fail(APIError(404, "not_found", "Unknown route."))
            return
        filename, media = ASSETS[url.path]
        self.reply(200, Path(__file__).with_name(filename).read_bytes(), media)

    def read_json(self, limit=1024):
        if self.headers.get_content_type() != "application/json":
            raise APIError(415, "invalid_request", "Send an application/json request.")
        try:
            size = int(self.headers["Content-Length"])
        except (ValueError, TypeError):
            raise APIError(411, "invalid_request", "A Content-Length header is required.")
        if not 0 < size <= limit:
            raise APIError(413, "invalid_request", "The request must contain 1 to {} bytes.".format(limit))
        try:
            return json.loads(self.rfile.read(size))
        except (ValueError, RecursionError):
            raise APIError(400, "invalid_request", "Invalid JSON.")

    def annotation_request(self, route):
        now = int(time.time() * 1000)
        try:
            if self.headers.get("Sec-Fetch-Site") == "cross-site":
                raise APIError(403, "cross_site", "Open the private forecast site to record observations.")
            if route == "/api/observations/status":
                result = observation_response(eyewitness.status(self.server.observations_db, now))
            elif route == "/api/push/key":
                result = {"public_key": reminders.public_key(self.server.reminders_db)}
            elif route == "/api/observations":
                result = observation_response(eyewitness.save(self.server.observations_db, self.read_json(), self.server.home, now))
            else:
                data = self.read_json(limit=4096)
                if route == "/api/push/subscribe":
                    reminders.subscribe(self.server.reminders_db, data)
                else:
                    reminders.unsubscribe(self.server.reminders_db, data)
                result = {"ok": True}
        except APIError as exc:
            self.fail(exc)
            return
        except eyewitness.Error as exc:
            self.fail(APIError(exc.status, "observation_error", str(exc)))
            return
        except reminders.InvalidSubscription as exc:
            self.fail(APIError(400, "invalid_subscription", str(exc)))
            return
        except (OSError, sqlite3.Error) as exc:
            logging.error("Private observation storage unavailable (%s)", type(exc).__name__)
            self.fail(APIError(503, "unavailable", "Observation storage is unavailable. Please retry."))
            return
        self.json_reply(200, result)

    def do_POST(self):
        if self.path in ("/api/observations", "/api/push/subscribe", "/api/push/unsubscribe"):
            self.annotation_request(self.path)
            return
        version_two = self.path == "/api/forecast?version=2"
        if self.path != "/api/forecast" and not version_two:
            self.fail(APIError(404, "not_found", "Unknown route."))
            return
        try:
            data = self.read_json()
            home = data == {"place":"home"}
            location = self.server.home if home else coordinates(data)
            if version_two:
                now = time.time()
                products = {name: product_forecast(name, source, location, "home" if home else "current", now)
                            for name, source in self.server.products.items()}
                available = any(product["status"] != "unavailable" for product in products.values())
                self.json_reply(200 if available else 503, dict(version=2, as_of=utc(now), **products))
                return
            snapshot = self.server.products["grid"].read()
            result = forecast(snapshot, location, "home" if home else "current", time.time())
        except APIError as exc:
            self.fail(exc)
            return
        except (OSError, ValueError, KeyError, IndexError, TypeError, OverflowError) as exc:
            logging.error("Radar snapshot unavailable: %s", exc)
            self.fail(APIError(503, "unavailable", "A complete radar forecast is unavailable. Try again later."))
            return
        try:
            result["coast"] = coast_forecast(self.server.snapshot.with_name("coast.json"), time.time())
        except (OSError, ValueError, TypeError, KeyError) as exc:
            logging.error("Coast snapshot unavailable: %s", exc)
            result["coast"] = None
        self.json_reply(200, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--location", type=Path, required=True)
    parser.add_argument("--history-db", type=Path, help="Replay database (default: history.sqlite3 beside snapshot)")
    parser.add_argument("--port", type=int, default=8767)
    args = parser.parse_args()
    config = json.loads(args.location.read_text())
    home = coordinates({k:config[k] for k in ("latitude", "longitude")})
    server = Server(args.port, args.snapshot, home, args.history_db)
    try:
        server.serve_forever()
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
