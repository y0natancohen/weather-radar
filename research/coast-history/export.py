"""Run via SSH on the collector. Only export public Coast measurements and IMS radar."""

import base64
import gzip
import hashlib
import json
import os
import sqlite3
import sys
from pathlib import Path


def export(root, stream):
    db = sqlite3.connect(
        (root / "sources.sqlite3").as_uri() + "?mode=ro", uri=True, timeout=10
    )
    db.execute("BEGIN")
    ledger = {}
    for source, key in (("radar", "ims"), ("coast_minute", "299")):
        rows = db.execute(
            "SELECT observed, received, value FROM revision WHERE source=? AND key=? ORDER BY received,id",
            (source, key),
        )
        ledger[source] = [(t, r, json.loads(v)) for t, r, v in rows]
    db.close()
    with gzip.open(stream, "wt", compresslevel=2) as out:
        print(json.dumps(ledger, allow_nan=False), file=out)
        keys = sorted({d for _, _, d in ledger["radar"]})
        for key in keys:
            if len(key) != 64 or not all(c in "0123456789abcdef" for c in key):
                raise ValueError("Invalid tile digest")
            raw = (root / "tiles" / key[:2] / key).read_bytes()
            if hashlib.sha256(raw).hexdigest() != key:
                raise ValueError("Damaged radar tile")
            print(json.dumps([key, base64.b64encode(raw).decode()]), file=out)
        print(json.dumps(["complete", len(keys)]), file=out)


if __name__ == "__main__":
    os.nice(12)
    export(
        Path.home() / ".local/share/weather-radar-mobile/data/sources",
        sys.stdout.buffer,
    )
