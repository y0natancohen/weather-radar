"""Receipt-time history for the Jetson collectors and forecast publishers."""

import fcntl
import hashlib
import json
import math
import os
import re
import sqlite3
import tempfile
import time
import zlib
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Record:
    key: str
    observed: int
    value: object


SCHEMA = """
CREATE TABLE IF NOT EXISTS revision (
    id INTEGER PRIMARY KEY, source TEXT NOT NULL, key TEXT NOT NULL,
    observed INTEGER NOT NULL, received INTEGER NOT NULL, value TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS unfinished_revision ON revision(received) WHERE received=9223372036854775807;
CREATE INDEX IF NOT EXISTS record_history ON revision(source, key, observed, id DESC);
CREATE INDEX IF NOT EXISTS time_window ON revision(source, observed, received);
CREATE TABLE IF NOT EXISTS poll (
    key TEXT PRIMARY KEY, next_due INTEGER NOT NULL, failures INTEGER NOT NULL,
    last_success INTEGER, error TEXT
);
CREATE TABLE IF NOT EXISTS skipped (product TEXT, issued INTEGER, reason TEXT, PRIMARY KEY(product,issued));
CREATE TABLE IF NOT EXISTS issue (
    product TEXT NOT NULL, issued INTEGER NOT NULL, payload BLOB NOT NULL,
    PRIMARY KEY(product, issued)
);
"""


def encode(value):
    return json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":"))


class SourceStore:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.dbpath = self.root / "sources.sqlite3"
        with closing(self.connect()) as db:
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version < 2:
                db.execute("PRAGMA journal_mode=WAL")
                db.executescript("BEGIN IMMEDIATE;" + SCHEMA + "PRAGMA user_version=2; COMMIT;")
            elif version != 2:
                raise ValueError("Unsupported weather cache schema")

    @contextmanager
    def revision_lock(self, mode):
        with (self.root / ".receipts.lock").open("a") as lock:
            fcntl.flock(lock, mode)
            yield

    def connect(self):
        return sqlite3.connect(self.dbpath, timeout=10)

    def put(self, source, records, *, received=None):
        values = {}
        for record in records:
            if not record.key or type(record.observed) is not int:
                raise ValueError("Invalid observation identity or timestamp")
            key = (record.key, record.observed)
            value = encode(record.value)
            if key in values and values[key] != value:
                raise ValueError("Conflicting values in one provider batch")
            values[key] = value
        # The first commit makes the batch durable. The second publishes the receipt.
        # A process death between commits leaves a batch invisible until independently fetched again.
        pending = 2**63 - 1
        with self.revision_lock(fcntl.LOCK_EX), closing(self.connect()) as db:
            with db:
                db.execute("BEGIN IMMEDIATE")
                db.execute("DELETE FROM revision WHERE received=9223372036854775807")
                changed = []
                for (key, observed), value in values.items():
                    prior = db.execute(
                        "SELECT value FROM revision WHERE source=? AND key=? AND observed=? "
                        "ORDER BY id DESC LIMIT 1", (source, key, observed)
                    ).fetchone()
                    if prior is None or value != prior[0]:
                        changed.append((source, key, observed, value, pending))
                db.executemany("INSERT INTO revision(source,key,observed,value,received) VALUES(?,?,?,?,?)", changed)
            if changed:
                with db:
                    stamp = math.ceil(time.time()) if received is None else received
                    db.execute("UPDATE revision SET received=? WHERE received=9223372036854775807", (stamp,))
            return len(changed)

    def rows(self, source, start, end, as_of):
        with self.revision_lock(fcntl.LOCK_SH), closing(self.connect()) as db:
            rows = db.execute(
                "SELECT key,observed,value FROM revision WHERE id IN "
                "(SELECT MAX(id) FROM revision WHERE source=? AND observed BETWEEN ? AND ? "
                "AND received<=? GROUP BY key,observed) ORDER BY observed,key",
                (source, start, end, as_of),
            )
            return [Record(k, t, json.loads(v)) for k, t, v in rows]

    def tile_path(self, digest):
        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError("Invalid weather tile digest")
        return self.root / "tiles" / digest[:2] / digest

    def radar_tiles(self, stamps, as_of):
        stamps = list(stamps)
        frames = {r.observed: r.value for r in self.rows("radar", min(stamps), max(stamps), as_of)
                  if r.key == "ims"}
        result = []
        for stamp in stamps:
            if stamp not in frames:
                raise FileNotFoundError(f"No eligible radar scan for {stamp}")
            digest = frames[stamp]
            path = self.tile_path(digest)
            if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError(f"Radar tile digest mismatch for {stamp}")
            result.append((path, digest))
        return result

    def tile(self, source, key, observed, body, *, received=None):
        digest = hashlib.sha256(body).hexdigest()
        path = self.tile_path(digest)
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
                tmp = Path(out.name)
                try:
                    out.write(body)
                    out.flush()
                    os.fsync(out.fileno())
                    os.replace(tmp, path)
                finally:
                    tmp.unlink(missing_ok=True)
        self.put(source, [Record(key, observed, digest)], received=received)
        return digest

    def poll(self, key):
        with closing(self.connect()) as db:
            db.row_factory = sqlite3.Row
            row = db.execute("SELECT * FROM poll WHERE key=?", (key,)).fetchone()
            return dict(row) if row is not None else None

    def set_poll(self, key, next_due, failures, last_success, error):
        with closing(self.connect()) as db, db:
            db.execute("INSERT OR REPLACE INTO poll VALUES(?,?,?,?,?)",
                       (key, next_due, failures, last_success, error))

    def extend_cooldown(self, key, until, error):
        with closing(self.connect()) as db, db:
            db.execute(
                "INSERT INTO poll VALUES(?,?,1,NULL,?) ON CONFLICT(key) DO UPDATE SET "
                "next_due=excluded.next_due,error=excluded.error WHERE excluded.next_due>poll.next_due",
                (key, until, error),
            )

    def record_skip(self, product, issue, reason):
        with closing(self.connect()) as db, db:
            db.execute("INSERT OR REPLACE INTO skipped VALUES(?,?,?)", (product, issue, reason))

    def get_issue(self, product, issue):
        with closing(self.connect()) as db:
            row = db.execute("SELECT payload FROM issue WHERE product=? AND issued=?",
                             (product, issue)).fetchone()
            return json.loads(zlib.decompress(row[0])) if row else None

    def save_issue(self, product, issue, payload):
        value = zlib.compress(encode(payload).encode(), level=3)
        with closing(self.connect()) as db, db:
            db.execute("INSERT OR IGNORE INTO issue VALUES(?,?,?)", (product, issue, value))
            stored = db.execute("SELECT payload FROM issue WHERE product=? AND issued=?",
                                (product, issue)).fetchone()[0]
        return json.loads(zlib.decompress(stored))
