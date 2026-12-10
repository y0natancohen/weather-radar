"""Private eyewitness observations. Timestamps are UTC epoch milliseconds."""
import argparse
from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
import time
from uuid import UUID

from champion import CLASSES

WINDOW = 20 * 60 * 1000
WRITES_PER_MINUTE = 30
STOP = "no data"


class Error(ValueError):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


def initialize(path):
    os.close(os.open(str(path), os.O_RDWR | os.O_CREAT, 0o600))
    with closing(sqlite3.connect(str(path))) as db, db:
        db.executescript("""
            CREATE TABLE IF NOT EXISTS events (
                id TEXT PRIMARY KEY NOT NULL, condition TEXT NOT NULL,
                tap_at INTEGER NOT NULL, observed_at INTEGER NOT NULL, received_at INTEGER NOT NULL,
                place TEXT, latitude REAL, longitude REAL, accuracy REAL, fix_at INTEGER,
                source TEXT NOT NULL DEFAULT 'eyewitness'
            );
            CREATE INDEX IF NOT EXISTS event_time ON events(observed_at);
            CREATE INDEX IF NOT EXISTS receipt_time ON events(received_at);
        """)


def reader(path):
    uri = Path(path).resolve().as_uri() + "?mode=ro"
    db = sqlite3.connect(uri, uri=True)
    db.row_factory = sqlite3.Row
    return db


def timestamp(value):
    return type(value) is int and 0 < value < 2**63


def bounded(value, low, high):
    return type(value) in (float, int) and low <= value <= high


def validated(data, home):
    if not isinstance(data, dict) or set(data) != {"id", "condition", "observed_at", "location"}:
        raise Error(400, "Include an event ID, condition, observation time and location.")
    try:
        valid_id = isinstance(data["id"], str) and str(UUID(data["id"])) == data["id"]
    except ValueError:
        valid_id = False
    if not valid_id:
        raise Error(400, "Use a canonical UUID for the event ID.")
    condition, tap, location = data["condition"], data["observed_at"], data["location"]
    if condition not in CLASSES + [STOP] or not timestamp(tap):
        raise Error(400, "Use a weather button and an observation time in epoch milliseconds.")
    event = dict(id=data["id"], condition=condition, tap_at=tap, place=None,
                 latitude=None, longitude=None, accuracy=None, fix_at=None)
    if condition == STOP:
        if location is not None:
            raise Error(400, "Ending an observation does not take a location.")
    elif location == {"place": "home"}:
        event.update(place="home", latitude=home[0], longitude=home[1])
    elif isinstance(location, dict) and set(location) == {"latitude", "longitude", "accuracy", "fix_at"}:
        if (not bounded(location["latitude"], -90, 90) or not bounded(location["longitude"], -180, 180)
                or not bounded(location["accuracy"], 0, 41000000) or not timestamp(location["fix_at"])
                or abs(location["fix_at"] - tap) > 2 * 60000):
            raise Error(400, "Get a fresh phone location with valid coordinates and accuracy.")
        event.update(location, place="current")
    else:
        raise Error(400, "Choose Home or use your current phone location.")
    return event


def public_event(row):
    if row is None:
        return None
    event = {key: row[key] for key in ("id", "condition", "observed_at", "place", "latitude", "longitude")}
    event["expires_at"] = None if event["condition"] == STOP else event["observed_at"] + WINDOW
    return event


def latest(db):
    return public_event(db.execute("SELECT * FROM events ORDER BY observed_at DESC, rowid DESC LIMIT 1").fetchone())


def status(path, now):
    with closing(reader(path)) as db:
        return dict(latest=latest(db), server_time=now)


def save(path, data, home, now, source="eyewitness"):
    event = validated(data, home)
    event["source"] = source
    with closing(sqlite3.connect(str(path))) as db, db:
        db.row_factory = sqlite3.Row
        db.execute("BEGIN IMMEDIATE")
        previous = db.execute("SELECT * FROM events WHERE id=?", (event["id"],)).fetchone()
        if previous is not None:
            # Home coordinates can be reconfigured between an accepted tap and its retry.
            keys = set(event) - ({"latitude", "longitude"} if event["place"] == "home" else set())
            if any(event[key] != previous[key] for key in keys):
                raise Error(409, "This event ID already belongs to another observation.")
            receipt = public_event(previous)
        else:
            tap = event["tap_at"]
            if not now - 86400000 <= tap <= now + 60000:
                raise Error(400, "Check the phone clock and take a fresh observation.")
            if source == "eyewitness":
                count = db.execute("SELECT count(*) FROM events WHERE received_at BETWEEN ? AND ?",
                                   (now - 60000, now)).fetchone()[0]
                if count >= WRITES_PER_MINUTE:
                    raise Error(429, "Too many observations. Wait a minute and retry.")
            # A slightly fast phone clock cannot move the expiry into the future by more than 20 minutes.
            event.update(observed_at=min(tap, now), received_at=now)
            db.execute("""
                INSERT INTO events (id,condition,tap_at,observed_at,received_at,place,latitude,longitude,accuracy,fix_at,source)
                VALUES (:id,:condition,:tap_at,:observed_at,:received_at,:place,:latitude,:longitude,:accuracy,:fix_at,:source)
            """, event)
            receipt = public_event(event)
        return dict(receipt=receipt, latest=latest(db), server_time=now)


def interval(event, end):
    if event["condition"] == STOP:
        return None
    start = event["observed_at"]
    until = min(start + WINDOW, end)
    if start < until:
        return dict(event, valid_from=start, valid_until=until)
    return None


def export_rows(path, kind, now):
    if kind not in ("events", "intervals"):
        raise ValueError("Choose events or intervals.")
    with closing(reader(path)) as db:
        previous = None
        for row in db.execute("SELECT * FROM events WHERE observed_at <= ? ORDER BY observed_at, rowid", (now,)):
            event = dict(row)
            if kind == "events":
                yield event
            elif previous is not None:
                segment = interval(previous, event["observed_at"])
                if segment is not None:
                    yield segment
            previous = event
        if kind == "intervals" and previous is not None:
            segment = interval(previous, now)
            if segment is not None:
                yield segment


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", required=True, type=Path)
    parser.add_argument("--export", required=True, choices=("events", "intervals"))
    args = parser.parse_args()
    for record in export_rows(args.db, args.export, int(time.time() * 1000)):
        print(json.dumps(record, allow_nan=False))
