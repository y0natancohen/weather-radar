"""Rebuild the private v3 benchmark from the verified matched Coast replay."""
import json
from pathlib import Path

import numpy as np

from rps_score import REFERENCE_SHA256, LEADS, VERSION, benchmark_parser, read_json, report
from rain_target import rate_observed
from run_output import run_output
from score import checksum

PANEL_SHA256 = "19d4949f44f374c0e68b54e4aa71a7f6efb37b6052be800c1c24ec4332d6cad5"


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
        raise ValueError("Missing registered outcome")
    return labels, previous


def freeze(panel, destination, submission):
    if checksum(panel) != PANEL_SHA256:
        raise ValueError("Unexpected Coast replay panel")
    with np.load(panel) as data:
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
    registered = dict(incumbent=incumbent, labels=labels, previous=previous)
    with run_output(destination / VERSION) as staging:
        path = staging / "benchmark.json"
        path.write_text(json.dumps(registered, sort_keys=True, allow_nan=False, separators=(",", ":")))
        if checksum(path) != REFERENCE_SHA256:
            raise ValueError(f"Unexpected benchmark digest {checksum(path)}")


if __name__ == "__main__":
    parser = benchmark_parser(__doc__)
    parser.add_argument("panel", type=Path, help="verified coast-inputs.npz from the rate study")
    parser.add_argument("--incumbent", type=Path, required=True, help="native registered submission")
    args = parser.parse_args()
    freeze(args.panel, args.data, args.incumbent)
