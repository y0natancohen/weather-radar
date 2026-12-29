"""Rebuild the private v3 benchmark from the verified matched Coast replay."""
import json
from pathlib import Path

import numpy as np

from rps_score import CONTRACT, FROZEN_SHA256, LEADS, VERSION, benchmark_parser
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
        raise ValueError("Missing frozen outcome")
    return labels, previous


def freeze(panel, destination):
    if checksum(panel) != PANEL_SHA256:
        raise ValueError("Unexpected Coast replay panel")
    with np.load(panel) as data:
        select = data["split"] == 1
        issues = data["issue"][select].tolist()
        labels, previous = observations(issues, data["ticks"][select])
        mass = data["mass"][select][:, [h // 5 for h in LEADS]]
    if len(issues) != 561 or issues != sorted(set(issues)):
        raise ValueError("Unexpected issue schedule")
    # The v7 bars describe totals. Use only the training-set conditional frequencies.
    bridge = json.loads(Path(__file__).with_name("v7-rate-map.json").read_bytes())
    matrix = np.array([bridge[str(h)] for h in LEADS])
    rate = np.einsum("nhi,hij->nhj", mass, matrix)
    np.testing.assert_array_equal(rate[:, :, 0], mass[:, :, 0])
    incumbent = dict(**CONTRACT, model="tel_aviv_unified_v7",
                     issues=list(zip(issues, rate.tolist(), strict=True)))
    frozen = dict(incumbent=incumbent, labels=labels, previous=previous)
    with run_output(destination / VERSION) as staging:
        path = staging / "benchmark.json"
        path.write_text(json.dumps(frozen, sort_keys=True, allow_nan=False, separators=(",", ":")))
        if checksum(path) != FROZEN_SHA256:
            raise ValueError(f"Unexpected benchmark digest {checksum(path)}")


if __name__ == "__main__":
    parser = benchmark_parser(__doc__)
    parser.add_argument("panel", type=Path, help="verified coast-inputs.npz from the rate study")
    args = parser.parse_args()
    freeze(args.panel, args.data)
