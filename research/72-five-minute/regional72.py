"""Replay the frozen regional v6 predictor at Coast, including intermediate truth."""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "coast-transfer"))
import now_replay
from panel59 import nowcast
from spatial72 import PANEL, inputs, t

from serving import regional, transitions

RECEIPTS = "e4ad684589e1e5c529bfad3fab305d5dc3a15926d2680e018d425dc6851d85e4"
GAUGE = "7f1a01da7061130795b603837457cec1a5acbd0577aa67f52ebb104cf3dc18b5"
MINUTES = np.arange(0, 61, 5)


def verify(path, expected):
    if t.checksum(path) != expected:
        raise ValueError(f"Unexpected data version for {path.name}")


def load(panel_file, radar):
    verify(panel_file, PANEL)
    verify(radar / "recent.gz", RECEIPTS)
    verify(R / "32-maximum/gauge.csv.gz", GAUGE)
    with np.load(panel_file) as p:
        panel = dict(p)
    with gzip.open(radar / "recent.gz") as f:
        recent = json.load(f)
    return panel, recent


def smooth(panel, radar):
    minutes = panel["issue"]
    saved = R / "coast-transfer/now_predictions.csv.gz"
    ref = json.loads((saved.parent / "now_replay.json").read_bytes())
    verify(saved, ref["archive_sha256"])
    verify(R / "59-local/model.json", ref["fit_sha256"])
    with gzip.open(saved) as archive:
        times, value = np.loadtxt(archive, delimiter=",").T
    index = np.searchsorted(minutes, times)
    np.testing.assert_array_equal(minutes[index], times)
    unknown = np.ones(len(minutes), dtype=bool)
    unknown[index] = False
    jobs = [
        paths
        for (_, paths), use in zip(inputs(radar, panel), unknown, strict=True)
        if use
    ]
    results = []
    with ProcessPoolExecutor(max_workers=6) as pool:
        for i, values in enumerate(pool.map(now_replay.project, jobs, chunksize=32)):
            results.append(values)
            if i % 512 == 0:
                print(f"Now replay {i} / {len(jobs)}", flush=True)
    output = np.empty(len(minutes))
    output[index] = value
    output[unknown] = np.asarray(results)[:, -1]
    np.testing.assert_allclose(
        np.asarray(results)[:, :5],
        panel["x"][unknown][:, [0, 1, 2, 12, 13]],
        rtol=0,
        atol=5e-7,
    )
    return output


def outcomes(mm, start, issue):
    index = (issue[:, None] - start + MINUTES).ravel()
    if np.any(index < 0) or np.any(index >= len(mm)):
        raise ValueError("Gauge series does not span requested times")
    labels = t.labels(mm, index).reshape(len(issue), -1)
    groups = t.clusters(mm, index, start)[0].reshape(labels.shape)
    return labels, groups


def gauge(panel, recent):
    past, _, weights, mm, start = t.replay.data()
    issue, receipt = panel["issue"], panel["receipt"]
    np.testing.assert_array_equal(past, issue[~receipt])
    np.testing.assert_array_equal(weights, panel["weights"][~receipt])
    np.testing.assert_array_equal(panel["weights"][receipt], 1)
    readings = sorted((int(k), v) for k, v in recent["minutes"].items())
    times, amounts = map(np.asarray, zip(*readings, strict=True))
    if (
        np.any(times % 60)
        or np.any(np.diff(times) <= 0)
        or not np.isfinite(amounts).all()
        or np.any(amounts < 0)
        or times[0] // 60 < start + len(mm)
    ):
        raise ValueError("Invalid receipt gauge series")
    mm = np.pad(mm, (0, issue[-1] + 63 - start - len(mm)), constant_values=np.nan)
    mm[times // 60 - start] = amounts
    labels, groups = outcomes(mm, start, issue)
    np.testing.assert_array_equal(labels[:, [0, 3, 6, 12]], panel["labels"])
    return labels, groups


def anchors(panel, now):
    x, tracks = panel["x"], panel["tracks"]
    rows = {}
    for j, h in enumerate(t.LEADS):
        rows[h] = t.design(x, j)[1]
        if j:
            rows[h] = np.column_stack([rows[h], tracks[:, j, j]])
    base = regional._probabilities(rows)
    np.testing.assert_allclose(
        np.column_stack([base[h][0] for h in t.LEADS]),
        panel["current"],
        rtol=0,
        atol=1e-10,
    )
    neural = transitions.neural(x, tracks)
    prob = np.column_stack(
        [
            now,
            transitions.blend15(base[15][0], neural[:, 0]),
            transitions.conditional(rows[30][:, 1:]),
            neural[:, 2],
        ]
    )
    # The panel stores exact 3×3 rank means. The serving blur uses float32.
    local = x[:, 12:14].astype(np.float32).astype(float)
    _, current = nowcast.predict(*x[:, :3].T, *local.T)
    shares = np.stack([current, *(base[h][1] for h in t.LEADS)], axis=1)
    mass = np.concatenate([1 - prob[..., None], prob[..., None] * shares], axis=2)
    if not np.isfinite(mass).all() or mass.min() < 0:
        raise ValueError("Invalid class probabilities")
    np.testing.assert_allclose(mass.sum(axis=2), 1, rtol=0, atol=1e-12)
    return prob, mass


def verify_future(panel, prob):
    for j, h in enumerate(t.LEADS):
        path = R / ("70-dual-hour" if h == 60 else "69-regional-release")
        with np.load(path / f"lead{h}.npz") as archive:
            mask = panel["validation"][:, j] | panel["test"][:, j]
            key = "p" if h == 60 else "candidate"
            np.testing.assert_array_equal(
                panel["issue"][mask] * 60, archive["issue"][: mask.sum()]
            )
            np.testing.assert_allclose(
                prob[mask, j + 1], archive[key][: mask.sum()], rtol=0, atol=1e-10
            )


def assemble(panel, recent, now):
    issue = panel["issue"]
    if np.any(np.diff(issue) <= 0) or np.any(issue % 5):
        raise ValueError("Expect unique, ordered five-minute UTC issues")
    labels, groups = gauge(panel, recent)
    prob, mass = anchors(panel, now)
    verify_future(panel, prob)
    # One split for every horizon prevents a long-lead training window from
    # reaching into the scan history of the next block.
    masks = t.replay.splits(issue, 60)
    split = np.select(masks, (0, 1, 2), default=-1)
    x = np.column_stack([panel["x"], panel["tracks"].reshape(len(issue), -1)])
    if not np.all(np.isfinite(x)):
        raise ValueError("Missing radar features")
    data = {
        "issue": issue * 60,
        "split": split,
        "receipt": panel["receipt"],
        "weight": panel["weights"].astype(float),
        "prob": prob,
        "mass": mass,
        "x": x,
        "label": labels,
        "group": groups[:, 0],
        "target_group": groups,
    }
    return dict(
        target_id=t.TARGET,
        **{name: values[split >= 0] for name, values in data.items()},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path)
    parser.add_argument("radar", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    panel, recent = load(args.panel, args.radar)
    now = smooth(panel, args.radar)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **assemble(panel, recent, now))


if __name__ == "__main__":
    main()
