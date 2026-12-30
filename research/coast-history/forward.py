"""Take a bounded copy of public gauge measurements from the Mac verifier."""

import gzip
import json
import sqlite3
import sys
from pathlib import Path


def snapshot(root, database):
    with gzip.open(root / "ledger.gz") as stream:
        last = max(t for t, _, _ in json.loads(stream.readline())["coast_minute"])
    db = sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)
    values = list(
        db.execute(
            "SELECT minute * 60, mm FROM gauge WHERE minute * 60 <= ? ORDER BY minute",
            (last,),
        )
    )
    db.close()
    (root / "forward.json").write_text(json.dumps(values, allow_nan=False))


if __name__ == "__main__":
    snapshot(*map(Path, sys.argv[1:]))
