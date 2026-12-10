"""Archive the forecasts that were visible on the phone during the shadow comparison."""

import argparse
import json
import time
from pathlib import Path

from source_store import SourceStore


def capture(root, data):
    store = SourceStore(root)
    status = {}
    for product in ("coast", "grid"):
        path = data / (product + ".json")
        try:
            with path.open("rb") as stream:
                payload = json.load(stream)
        except FileNotFoundError:
            status[product] = "missing"
            continue
        received = time.time()
        issue = payload["issue_time"]
        if type(issue) != int or issue % 300 or issue > received:
            raise ValueError("Invalid live issue clock")
        if store.get_issue("production_" + product, issue) is None:
            payload["archived_at"] = received
            store.save_issue("production_" + product, issue, payload)
        status[product] = issue
    return status


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(capture(args.root, args.data)))
