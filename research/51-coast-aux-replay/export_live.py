"""Read only Coast model inputs, public station rain, and probabilities from the live ledger."""

import argparse
import gzip
import json
import sqlite3
import sys
import time
import zlib
from contextlib import closing
from pathlib import Path


def export(path, as_of=None):
    now = int(time.time())
    stamp = now if as_of is None else as_of
    if stamp > now:
        raise ValueError("Future snapshot cutoff")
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
                if packet["archived_at"] > stamp:
                    continue
                production[t] = {
                    "at": packet["archived_at"],
                    "model": packet["model"],
                    "leads": [
                        [r["lead_minutes"], r["wet_probability"], r["active"]]
                        for r in packet["leads"]
                    ],
                }
                if "phase51" in packet:
                    production[t]["phase51"] = packet["phase51"]
            else:
                if packet["read_finished_at"] > stamp:
                    continue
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
                (issue + (lead + 5) * 60) // 86400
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
                    (freeze, day * 86400 - 540, (day + 1) * 86400 - 1),
                )
            }
            for t in production:
                for h in (15, 30, 60):
                    end = t + (h + 5) * 60
                    if end // 86400 == day:
                        samples = [frozen.get(m) for m in range(end - 540, end + 1, 60)]
                        if None not in samples:
                            final_labels[f"{t}/{h}"] = int(any(v > 0 for v in samples))
    return {
        "as_of": stamp,
        "production": production,
        "features": features,
        "rain": rain,
        "final_labels": final_labels,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--as-of", type=int, help="Snapshot cutoff in UTC epoch seconds"
    )
    args = parser.parse_args()
    path = (
        Path.home() / ".local/share/weather-radar-mobile/data/sources/sources.sqlite3"
    )
    sys.stdout.buffer.write(
        gzip.compress(json.dumps(export(path, args.as_of), allow_nan=False).encode())
    )
