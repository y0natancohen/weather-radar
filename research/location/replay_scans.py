"""Project the exact on-time radar quartets on the archived Coast issue calendar."""

import argparse
import base64
import gzip
import hashlib
import io
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import radar_gps as radar

HERE = Path(__file__).resolve().parent
COAST = HERE.parent / "coast-transfer/decision/coast.json.gz"


def quartet(revisions, issue, extra=0):
    chosen = []
    for age in (25, 20, 15, 10):
        key = str(issue - (age + extra * 5) * 60)
        available = [
            (received, idx, digest)
            for idx, (received, digest) in enumerate(revisions.get(key, ()))
            if received <= issue
        ]
        if not available:
            return None
        received, _, digest = max(available)
        chosen.append((received, digest))
    return chosen


def run(ledger, output):
    with gzip.open(ledger) as stream:
        data = json.load(stream)
    with gzip.open(COAST) as stream:
        schedule = json.load(stream)

    @lru_cache(maxsize=12)
    def frame(digest):
        raw = base64.b64decode(data["images"][digest], validate=True)
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError("Invalid archive image")
        return radar.grid.live.image_fields(io.BytesIO(raw))

    records = []
    for t, _ in schedule["issues"]:
        for extra in range(4):
            selected = quartet(data["radar"], t, extra)
            if selected is not None:
                break
        if selected is None:
            continue
        received, images = zip(*selected, strict=True)
        x, p, motion = radar.extract(
            [frame(k) for k in images], radar.PIXELS[:1], extra_steps=extra
        )
        records.append((t, extra, received, images, x[0], p[0], motion[0]))
    t, extra, receipts, digests, x, p, motion = zip(*records, strict=True)
    print(len(t), len(schedule["issues"]))
    np.savez_compressed(
        output,
        issue=t,
        extra=extra,
        received=receipts,
        images=digests,
        x=x,
        p=p,
        motion=motion,
        names=radar.NAMES,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("ledger", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    run(args.ledger, args.output)
