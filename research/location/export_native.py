"""Export only the weather revisions needed to reproduce the December calibration."""

import gzip
import json
import pathlib
import sqlite3
import sys


def export():
    path = (
        pathlib.Path.home()
        / ".local/share/weather-radar-mobile/data/sources/sources.sqlite3"
    )
    db = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
    try:
        query = """SELECT source,key,observed,received,value FROM revision
                 WHERE source IN ('station','coast_minute','metar','gfs')
                   AND received<=1797488100 AND observed BETWEEN 1797066900 AND 1797491700
                 ORDER BY received,id"""
        items = [
            [src, k, t, r, json.loads(val)] for src, k, t, r, val in db.execute(query)
        ]
        sys.stdout.buffer.write(
            gzip.compress(json.dumps(items, allow_nan=False).encode(), mtime=0)
        )
    finally:
        db.close()


if __name__ == "__main__":
    export()
