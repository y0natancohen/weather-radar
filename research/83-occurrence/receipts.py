"""Read the production timestamps and model IDs only, without exporting any grid."""

import json
import sqlite3
import zlib
from pathlib import Path

path = Path.home() / ".local/share/weather-radar-mobile/data/sources/sources.sqlite3"
with sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=5) as db:
    db.execute("PRAGMA query_only=ON")
    for product, issued, payload in db.execute(
        """SELECT product,issued,payload FROM issue WHERE product IN
        ('production_coast','production_champion','production_grid')
        AND ((issued BETWEEN 1795669800 AND 1797571200) OR issued BETWEEN 1798612800 AND 1798627800)
        ORDER BY product, issued"""
    ):
        row = json.loads(zlib.decompress(payload))
        assert row["issue_time"] == issued
        fields = {k: row[k] for k in ("published_at", "archived_at", "model", "scan_time") if k in row}
        print(
            json.dumps(
                dict(fields, product=product, issued=issued, matched=row.get("coast_cell") is not None)
            )
        )
