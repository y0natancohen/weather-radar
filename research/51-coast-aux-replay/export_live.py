"""Read only Coast model inputs, public station rain, and probabilities from the live ledger."""

import gzip
import json
import sqlite3
import sys
import time
import zlib
from contextlib import closing
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rain_target import TARGET, observed


def export(path):
    stamp = int(time.time())
    with closing(sqlite3.connect("file:" + str(path) + "?mode=ro", uri=True)) as db:
        db.execute("BEGIN")
        production = {}
        features = {}
        for product, t, value in db.execute(
            "SELECT product,issued,payload FROM issue WHERE product IN (?,?) AND issued<=?",
            ("production_coast", "coast-auxiliary-inputs-v1", stamp),
        ):
            packet = json.loads(zlib.decompress(value))
            if packet["issue_time"] != t:
                raise ValueError("Ledger slot differs from archived issue")
            if product == "production_coast":
                if packet["station"] != "coast" or packet["archived_at"] < t:
                    raise ValueError("Invalid Coast production receipt")
                production[t] = {
                    "at": packet["archived_at"],
                    "model": packet["model"],
                    "leads": [
                        [r["lead_minutes"], r["wet_probability"], r["active"]]
                        for r in packet["leads"]
                    ],
                }
            else:
                if not (
                    packet["champion"]["captured_at"]
                    <= packet["read_started_at"]
                    <= packet["read_finished_at"]
                ) or any(ref["received"] > t for ref in packet["input_revisions"]):
                    raise ValueError("Invalid auxiliary receipt sequence")
                features[t] = {
                    k: packet[k]
                    for k in ("read_finished_at", "input_as_of", "champion", "features")
                }
        rain = {
            t: json.loads(value)
            for t, value in db.execute(
                "SELECT observed,value FROM revision WHERE id IN "
                "(SELECT MAX(id) FROM revision WHERE source='coast_minute' AND key='299' AND received<=? GROUP BY observed)",
                (stamp,),
            )
        }
        final_labels = {}
        days = sorted(
            {
                (issue + (lead + 2) * 60) // 86400
                for issue in production
                for lead in (15, 30, 60)
            }
        )
        for day in days:
            freeze = (day + 2) * 86400
            if freeze > stamp:
                continue
            frozen = {
                t: json.loads(value)
                for t, value in db.execute(
                    "SELECT observed,value FROM revision WHERE id IN "
                    "(SELECT MAX(id) FROM revision WHERE source='coast_minute' AND key='299' "
                    "AND received<=? AND observed BETWEEN ? AND ? GROUP BY observed)",
                    (freeze, day * 86400 - 240, (day + 1) * 86400 - 1),
                )
            }
            for t in production:
                for h in (15, 30, 60):
                    end = t + (h + 2) * 60
                    if end // 86400 == day:
                        label = observed(frozen, t + h*60, unit=60)
                        if label is not None:
                            final_labels[f"{t}/{h}"] = int(label > 0)
    return {
        "target_id": TARGET,
        "as_of": stamp,
        "production": production,
        "features": features,
        "rain": rain,
        "final_labels": final_labels,
    }


if __name__ == "__main__":
    path = (
        Path.home() / ".local/share/weather-radar-mobile/data/sources/sources.sqlite3"
    )
    sys.stdout.buffer.write(
        gzip.compress(json.dumps(export(path), allow_nan=False).encode())
    )
