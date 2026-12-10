"""Prepare a Coast champion HTTP request from the issue-time observation panel."""

import argparse
import json
import sys
from contextlib import redirect_stdout
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "47-gauge-fusion"))

with redirect_stdout(sys.stderr):
    from features47 import CLOCK, Network, index


def named(fields, values, prefixes):
    return {
        key: float(value)
        for key, value in zip(fields, values, strict=True)
        if key.startswith(prefixes) and np.isfinite(value)
    }


def packets(net, ids, lead):
    coast, kfar = map(net.sites.index, ("coast", "kfar"))
    x, fields, *_ = net.features(ids, coast, lead)
    hidden, *_ = net.features(ids, coast, lead, blocked=(coast,), mode="hidden")
    others = tuple(i for i in range(len(net.sites)) if i != kfar)
    donor, *_ = net.features(ids, coast, lead, blocked=others, mode="hidden")
    weather = tuple(
        {k.split("_")[0] + "_" for k in fields if not k.startswith("base_")}
    )
    for row, surface, peers in zip(x, hidden, donor, strict=True):
        yield {
            "features": named(fields, row, weather),
            "subsets": {
                "without_coast_surface": named(fields, surface, ("surface_",)),
                "kfar_peers": named(fields, peers, ("peer_", "geom_")),
            },
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("issue", type=datetime.fromisoformat)
    parser.add_argument("lead", type=int, choices=(15, 30, 60))
    parser.add_argument("reference", type=float)
    parser.add_argument("gate", choices=("active", "quiet"))
    args = parser.parse_args()
    stamp = args.issue
    if (
        stamp.utcoffset() is None
        or int(stamp.timestamp()) % 300
        or stamp.second
        or stamp.microsecond
    ):
        parser.error("Supply an offset-aware five-minute issue time")
    row = index(int(stamp.timestamp()) // 60)
    if not 264 <= row < len(CLOCK) - args.lead // 5 or not 0 <= args.reference <= 1:
        parser.error(
            "Issue outside the observation panel or invalid reference probability"
        )
    packet = next(packets(Network(), np.array([row]), args.lead))
    packet.update(
        lead_minutes=args.lead,
        reference_wet_probability=args.reference,
        active=args.gate == "active",
    )
    print(json.dumps(packet, allow_nan=False))
