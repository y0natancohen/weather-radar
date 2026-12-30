"""Rebuild the private v3 benchmark from the canonical Coast history."""
import json
from pathlib import Path

import numpy as np

from coast_data import matched_rows
from rps_score import REFERENCE_SHA256, LEADS, VERSION, benchmark_parser, read_json, report
from rain_target import rate_observed
from run_output import run_output
from score import checksum


def observations(issues, ticks):
    readings = {}
    for t, row in zip(issues, ticks.tolist(), strict=True):
        for offset, x in enumerate(row, -2):
            stamp = t + 60 * offset
            if x < 0 or readings.setdefault(stamp, x / 10) != x / 10:
                raise ValueError("Missing or conflicting gauge measurement")

    def label(t):
        value = rate_observed(readings, t, unit=60)
        return -1 if value is None else value

    labels = [[label(t + 60 * h) for h in LEADS] for t in issues]
    previous = [[label(t + 60 * (h - 5)) for h in LEADS] for t in issues]
    if np.any(np.asarray(labels) < 0):
        raise ValueError("Missing reference outcome")
    return labels, previous


def freeze(history, destination, submission):
    data = matched_rows(history)
    select = data["split"] == 1
    issues = data["issue"][select].tolist()
    labels, previous = observations(issues, data["ticks"][select])
    if len(issues) != 561 or issues != sorted(set(issues)):
        raise ValueError("Unexpected issue schedule")
    incumbent, _ = read_json(submission)
    selected = Path(__file__).resolve().parents[2] / "serving/champion.json"
    if incumbent["model"] != json.loads(selected.read_bytes())["model"]:
        raise ValueError("Expected a native replay of the configured champion")
    report(incumbent, np.asarray(labels), np.asarray(previous), issues)
    reference = dict(incumbent=incumbent, labels=labels, previous=previous)
    with run_output(destination / VERSION) as staging:
        path = staging / "benchmark.json"
        path.write_text(json.dumps(reference, sort_keys=True, allow_nan=False, separators=(",", ":")))
        if checksum(path) != REFERENCE_SHA256:
            raise ValueError(f"Unexpected benchmark digest {checksum(path)}")


if __name__ == "__main__":
    parser = benchmark_parser(__doc__)
    parser.add_argument("history", type=Path, help="registered Coast history.npz")
    parser.add_argument("--incumbent", type=Path, required=True, help="native reference submission")
    args = parser.parse_args()
    freeze(args.history, args.data, args.incumbent)
