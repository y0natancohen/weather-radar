"""Read indexed views of the canonical Coast history without unpacking unused radar images."""

import json
from pathlib import Path

import numpy as np
from score import checksum

COVERAGE = Path(__file__).resolve().parents[1] / "coast-history/coverage.json"


def open_history(path):
    if checksum(path) != json.loads(COVERAGE.read_bytes())["sha256"]:
        raise ValueError("Unexpected Coast history digest")
    return np.load(path, allow_pickle=False)


def matched_rows(path):
    with open_history(path) as data:
        return reconstruct(data, "matched")


def reconstruct(d, key):
    if key == "matched":
        split = d["matched_split"]
        sel = split > 0
        return {
            "issue": d["issue"][sel],
            "split": split[sel].astype(np.int64),
            "x": d["x"][sel],
            "mass": d["matched_mass"],
            "ticks": d["ticks"][sel].astype(np.int64),
            "group": d["matched_group"],
        }
    fields = ["x", "tracks", "labels", "groups", "issue", "current"]
    fields += (
        ["train", "validation", "test", "weights", "receipt"]
        if key == "regional"
        else ["test"]
    )
    return {
        k: d["issue"][d[key + "_index"]] // 60 if k == "issue" else d[key + "_" + k]
        for k in fields
    }
