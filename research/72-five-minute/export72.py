"""Stream a single public gauge and its forecast cell from a read-only ledger."""

import gzip
import json
import os
import sqlite3
import sys
import time
import zlib
from pathlib import Path

START = 1797638400  # 2026-12-19 UTC, after the release replay


def export(db, stream):
    db.execute("BEGIN")
    now = int(time.time())

    def write(key, row):
        stream.write(
            json.dumps([key, row], allow_nan=False, separators=(",", ":")) + "\n"
        )

    write("as_of", now)
    for row in db.execute(
        "SELECT observed,received,value,id FROM revision WHERE source=? AND key=? "
        "AND observed>=? AND received<=? ORDER BY observed,received,id",
        ("coast_minute", "299", START - 86400, now),
    ):
        write("gauge", row)
    for issue, raw in db.execute(
        "SELECT issued,payload FROM issue WHERE product=? AND issued>=? AND issued<? ORDER BY issued",
        ("production_champion", START, now // 300 * 300),
    ):
        data = json.loads(zlib.decompress(raw))
        grid = data["grid"]
        x, y = 461 - grid["x0"], 463 - grid["y0"]
        if not (
            issue == data["issue_time"]
            and 0 <= x < grid["width"]
            and 0 <= y < grid["height"]
            and data["coast_cell"] in (None, [x, y])
        ):
            raise ValueError("Invalid archived issue or station pixel")
        probs = []
        for lead in data["leads"]:
            wet = lead["wet_probability"][y][x]
            shares = lead["wet_shares"]
            if isinstance(shares[0], list):
                shares = shares[y][x]
            probs.append([lead["minutes"], wet, shares])
        write(
            "issued",
            [
                issue,
                data["model"],
                data["published_at"],
                data["archived_at"],
                data["coast_cell"] is not None,
                probs,
            ],
        )
    write("done", now)


if __name__ == "__main__":
    os.nice(12)
    path = (
        Path.home() / ".local/share/weather-radar-mobile/data/sources/sources.sqlite3"
    )
    connection = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=10)
    with connection, gzip.open(sys.stdout.buffer, "wt", compresslevel=2) as output:
        export(connection, output)
