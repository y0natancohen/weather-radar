"""Read only the Coast predictor evidence for the specified issue keys."""

import gzip
import json
import sqlite3
import sys
import zlib
from pathlib import Path

path = Path.home() / ".local/share/weather-radar-mobile/data/sources/sources.sqlite3"
issues = json.loads(sys.argv[1])
assert len(issues) == 656
rows = {}
with sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=5) as db:
    db.execute("PRAGMA query_only=ON")
    for t in issues:
        record = db.execute(
            "SELECT payload FROM issue WHERE product='production_coast' AND issued=?", (t,)
        ).fetchone()
        if record is None:
            continue
        row = json.loads(zlib.decompress(record[0]))
        rows[t] = {k: row[k] for k in ("issue_time", "phase51", "leads", "archived_at", "model") if k in row}
        if "motion" in row:
            rows[t]["motion"] = {"phase51_probabilities": row["motion"]["phase51_probabilities"]}
with gzip.GzipFile(fileobj=sys.stdout.buffer, mode="wb", mtime=0) as stream:
    stream.write(json.dumps(rows, allow_nan=False).encode())
