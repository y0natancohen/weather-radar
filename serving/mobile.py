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
from predictor import COAST84_MODEL, CONFIG, POLICY, QUARTER_MODEL, unique_keys, validate_snapshot


def decision(product, lead, probability):
    threshold = POLICY[product]["thresholds"][str(lead)]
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


def intensity(row, x, y):
    shares = row["wet_shares"]
    return shares[y][x] if isinstance(shares[0], list) else shares


def intermediate(snapshot, x, y, product):
    rows = []
    for a, b in zip(snapshot["leads"], snapshot["leads"][1:]):
        first, last = intensity(a, x, y), intensity(b, x, y)
        for h in range(a["minutes"] + 5, b["minutes"], 5):
            weight = (h - a["minutes"]) / (b["minutes"] - a["minutes"])
            left = (1 - weight) * a["wet_probability"][y][x]
            right = weight * b["wet_probability"][y][x]
            # Two dry anchors still carry conditional shares for motion-only rain.
            if left + right == 0:
                left, right = 1 - weight, weight
            wet = snapshot["intermediate"][str(h)][y][x]
            masses = [wet * ((left * i + right * j) / (left + right)) for i, j in zip(first, last)]
            rows.append(dict(lead_minutes=h, target_at=utc(snapshot["issue_time"] + h * 60),
                             probabilities=[1 - wet] + masses, **decision(product, h, wet)))
    return rows


def forecast(snapshot, location, place, now, *, timeline=False):
    """Render one cell from a validated champion snapshot."""
    issue = snapshot["issue_time"]
    scan = snapshot["scan_time"]
    age = now - issue
    x, y = cell(snapshot["grid"], *location)
    fused = [x, y] == snapshot["coast_cell"]
    if age >= (COAST_MAX_AGE_SECONDS if fused else MAX_AGE_SECONDS):
        raise APIError(503, "expired", "Radar updates are delayed. Try again later.")
    rows = []
    for row in snapshot["leads"]:
        lead = row["minutes"]
        shares = intensity(row, x, y)
        wet = row["wet_probability"][y][x]
        policy = "coast" if fused and lead else "grid"
        rows.append(dict(lead_minutes=lead, target_at=utc(row["target_time"]),
                         experimental=row["experimental"], probabilities=[1-wet]+[wet*s for s in shares],
                         **decision(policy, lead, wet)))
    classes = ["dry", "light", "moderate", "heavy", "violent"] if snapshot["model"] in (QUARTER_MODEL, COAST84_MODEL) else CLASSES
    result = dict(place=place, status="fresh" if age <= FRESH_SECONDS else "stale",
                issued_at=utc(issue), scan_at=utc(scan), classes=classes, forecasts=rows)
    if timeline:
        result["intermediate"] = intermediate(snapshot, x, y, "coast" if fused else "grid")
    return result


def coast_forecast(snapshot, now):
    """Expose the fused pixel to installed clients that expect a station view."""
    if snapshot["coast_cell"] is None or now - snapshot["issue_time"] >= COAST_MAX_AGE_SECONDS:
        return None
    x, y = snapshot["coast_cell"]
    rows = []
    for row in snapshot["leads"][1:]:
        wet = row["wet_probability"][y][x]
        rows.append(dict(lead_minutes=row["minutes"], target_at=utc(row["target_time"]),
                         wet_probability=wet, **decision("coast", row["minutes"], wet)))
    return dict(station="coast", model=snapshot["model"], issued_at=utc(snapshot["issue_time"]),
                forecasts=rows)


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
                data = json.load(stream, object_pairs_hook=unique_keys)
                validate_snapshot(data)
                self.data = data
                self.identity = identity
            return self.data


def unavailable(kind, reason, snapshot=None):
    return dict(product=kind, status="unavailable", reason=reason, forecasts=[],
                issued_at=utc(snapshot["issue_time"]) if snapshot else None,
                published_at=utc(snapshot["published_at"]) if snapshot else None)


def forecast_v2(snapshot, location, place, now):
    status = "fresh" if now - snapshot["issue_time"] <= FRESH_SECONDS else "delayed"
    published = utc(snapshot["published_at"])
    try:
        grid = forecast(snapshot, location, place, now, timeline=True)
    except APIError as exc:
        if exc.code not in ("outside_coverage", "expired"):
            raise
        grid = unavailable("grid", exc.code, snapshot)
    else:
        grid.update(product="grid", model=snapshot["model"], published_at=published, status=status)
    coast = coast_forecast(snapshot, now)
    if coast is not None:
        coast.update(product="coast", published_at=published, status=status)
    elif snapshot["coast_cell"] is None:
        coast = unavailable("coast", "missing")
    else:
        coast = unavailable("coast", "expired", snapshot)
    return dict(version=2, model=snapshot["model"], as_of=utc(now), grid=grid, coast=coast)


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
        self.snapshot = SnapshotFile(snapshot)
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
        browser = "Origin" in self.headers or "Sec-Fetch-Site" in self.headers
        if browser and self.headers.get("X-Rain-Scale") != "peak3-v2":
            self.fail(APIError(409, "forecast_scale", "Forecast categories have changed. Reload this page."))
            return
        try:
            data = self.read_json()
            home = data == {"place":"home"}
            location = self.server.home if home else coordinates(data)
        except APIError as exc:
            self.fail(exc)
            return
        try:
            snapshot = self.server.snapshot.read()
            now = time.time()
            if snapshot["published_at"] > now:
                raise ValueError("Forecast clock is in the future")
        except (OSError, ValueError) as exc:
            reason = "missing" if isinstance(exc, FileNotFoundError) else "invalid"
            logging.error("Champion snapshot unavailable (%s)", type(exc).__name__)
            if version_two:
                self.json_reply(503, dict(version=2, model=CONFIG["model"], as_of=utc(time.time()),
                                          grid=unavailable("grid", reason), coast=unavailable("coast", reason)))
            else:
                self.fail(APIError(503, "unavailable", "A complete radar forecast is unavailable. Try again later."))
            return
        place = "home" if home else "current"
        if version_two:
            result = forecast_v2(snapshot, location, place, now)
            available = any(result[kind]["status"] != "unavailable" for kind in ("grid", "coast"))
            self.json_reply(200 if available else 503, result)
            return
        try:
            result = forecast(snapshot, location, place, now)
        except APIError as exc:
            self.fail(APIError(503, "unavailable", str(exc)) if exc.code == "expired" else exc)
            return
        result["coast"] = coast_forecast(snapshot, now)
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
