"""Archive the served champion and its private expert inputs."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from predictor import validate_snapshot
from source_store import SourceStore

PRODUCTS = ("champion", "coast", "grid")


def read_product(path, product):
    with path.open("rb") as stream:
        payload = json.load(stream)
    received = time.time()
    issue = payload["issue_time"]
    if type(issue) is not int or issue % 300 or not 0 < issue <= received:
        raise ValueError("Invalid live issue clock")
    if product == "champion":
        validate_snapshot(payload)
        if payload["published_at"] > received:
            raise ValueError("Invalid champion publication clock")
    elif product == "coast":
        if [row["lead_minutes"] for row in payload["leads"]] != [15, 30, 60]:
            raise ValueError("Invalid Coast lead times")
        if any(type(row["wet_probability"]) not in (float, int) or not 0 <= row["wet_probability"] <= 1
               for row in payload["leads"]):
            raise ValueError("Invalid Coast probability")
    elif [row["minutes"] for row in payload["leads"]] != [0, 15, 30, 60]:
        raise ValueError("Invalid regional lead times")
    payload["archived_at"] = received
    return payload


def capture(root, data):
    store = SourceStore(root)
    status = {}
    for product in PRODUCTS:
        try:
            payload = read_product(data / (product + ".json"), product)
        except (OSError, ValueError, TypeError, KeyError, UnicodeError) as exc:
            status[product] = {"error": type(exc).__name__}
            continue
        issue = payload["issue_time"]
        if store.get_issue("production_" + product, issue) is None:
            store.save_issue("production_" + product, issue, payload)
        status[product] = issue
    return status


def observe(root, data, model_path):
    result = capture(root, data)
    if model_path is not None:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research/50-live-inputs"))
        import auxiliary
        model = json.loads(model_path.read_bytes()) if model_path.exists() else None
        result["auxiliary"] = auxiliary.tick(SourceStore(root), model)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--auxiliary-model", type=Path)
    args = parser.parse_args()
    result = observe(args.root, args.data, args.auxiliary_model)
    print(json.dumps(result))
    sys.exit(int(any(isinstance(result[p], dict) and "error" in result[p] for p in PRODUCTS)))
