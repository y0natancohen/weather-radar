"""Stream only archived Coast anchor probabilities for the local December 29 target day."""

import json
import sqlite3
import zlib
from pathlib import Path

START = 1798495200
STOP = START + 86400


def extract(db):
    db.execute("PRAGMA query_only=ON")
    rows = db.execute(
        """SELECT issued, payload FROM issue WHERE product='production_champion'
        AND issued >= ? AND issued < ? ORDER BY issued""",
        (START - 3600, STOP),
    )
    for issue, payload in rows:
        row = json.loads(zlib.decompress(payload))
        grid = row["grid"]
        x, y = 461 - grid["x0"], 463 - grid["y0"]
        if not (0 <= x < grid["width"] and 0 <= y < grid["height"]):
            raise ValueError("Coast outside grid")
        if (
            row["issue_time"] != issue
            or row["scan_time"] != issue - 600
            or row["coast_cell"] not in (None, [x, y])
            or [r["target_time"] for r in row["leads"]] != [issue + h * 60 for h in (0, 15, 30, 60)]
        ):
            raise ValueError("Invalid archive key")
        yield {
            "issue": issue,
            "model": row["model"],
            "matched": row["coast_cell"] is not None,
            "published": row["published_at"],
            "wet": [r["wet_probability"][y][x] for r in row["leads"]],
        }


if __name__ == "__main__":
    path = Path.home() / ".local/share/weather-radar-mobile/data/sources/sources.sqlite3"
    with sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=10) as db:
        print(json.dumps(list(extract(db)), allow_nan=False))
