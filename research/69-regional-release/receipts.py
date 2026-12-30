"""Reconstruct the post-study panel from a read-only, issue-time radar export."""

import argparse
import base64
import gzip
import hashlib
import io
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from benchmark69 import LEADS, grid, station, transitions


# A radar issue may predate the original export while its target was still
# in the future. Start after the earliest *verified* horizon boundary.
def last_verified(h):
    with np.load(
        Path(__file__).resolve().parents[1] / f"64-regional/lead{h}.npz"
    ) as panel:
        return int(panel["issue"][-1])


LAST = min(map(last_verified, LEADS))


def jobs(data):
    radar = {}
    for observed, received, digest in data["radar"]:
        if observed in radar:
            raise ValueError("Duplicate radar observation")
        radar[observed] = received, digest
    for t in range(LAST + 300, data["until"] + 1, 300):
        frames = []
        for age in (25, 20, 15, 10):
            observed = t - age * 60
            if observed not in radar or radar[observed][0] > t:
                break
            digest = radar[observed][1]
            raw = base64.b64decode(data["images"][digest], validate=True)
            if hashlib.sha256(raw).hexdigest() != digest:
                raise ValueError("Invalid archived scan")
            frames.append(raw)
        if len(frames) == 4:
            yield t, frames


def issue(job):
    t, raw = job
    frames = [grid.live.image_fields(io.BytesIO(body)) for body in raw]
    fields = (
        grid.live.features(frames, (2, 5, 8, 14))
        if any(f[0].any() for f in frames[-2:])
        else None
    )
    candidate, base = grid.regional.predict_with_base(frames, fields)
    x, y = np.subtract(grid.live.pixel(*grid.live.COAST), grid.live.CENTER) + 31
    point, tracks, _ = station(grid, frames, grid.live.COAST, 0)
    f = transitions.neural_features(point[None], tracks[None])[0]
    design = grid.regional.design(frames, fields)[30][y, x, 1:]
    return (
        t,
        [base[h][0][y, x] for h in LEADS],
        [candidate[h][0][y, x] for h in LEADS],
        f[0],
        design,
        f[2],
        [base[h][1][y, x] for h in LEADS],
    )


def replay(path, out):
    with gzip.open(path) as stream:
        data = json.load(stream)
    with ProcessPoolExecutor(
        4, initializer=grid.live.cv2.setNumThreads, initargs=(1,)
    ) as pool:
        result = list(pool.map(issue, jobs(data), chunksize=3))
    times, current, candidate, f15, f30, f60, shares = map(
        np.asarray, zip(*result, strict=True)
    )
    minutes = {t: mm for t, r, mm in data["coast_minute"] if r <= data["until"]}
    if len(minutes) != sum(r <= data["until"] for _, r, _ in data["coast_minute"]):
        raise ValueError("Duplicate Coast minute")
    coast = dict(data["coast"])
    if len(coast) != len(data["coast"]):
        raise ValueError("Duplicate station issue")
    readings = np.asarray(
        [
            [
                [minutes.get(t + 60 * (h + i), np.nan) for i in range(-2, 3)]
                for h in LEADS
            ]
            for t in times
        ]
    )
    station_p = np.asarray([coast.get(t, [np.nan] * 3) for t in times])
    np.testing.assert_allclose(
        candidate[:, 0],
        transitions.blend15(current[:, 0], transitions.neural_probability(f15)),
        rtol=0,
        atol=1e-8,
    )
    np.testing.assert_allclose(
        candidate[:, 1], transitions.conditional(f30), rtol=0, atol=1e-12
    )
    np.savez_compressed(
        out,
        issue=times,
        current=current,
        candidate=candidate,
        features15=f15,
        features30=f30,
        features60=f60,
        neural60=transitions.neural_probability(f60),
        shares=shares,
        readings=readings,
        coast=station_p,
        source=hashlib.sha256(path.read_bytes()).hexdigest(),
        until=data["until"],
    )
    print(
        len(times),
        np.isfinite(readings).all(axis=2).sum(axis=0),
        np.isfinite(station_p).sum(axis=0),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ledger", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    replay(args.ledger, args.output)
