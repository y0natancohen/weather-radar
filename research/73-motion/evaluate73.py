"""Select with grouped development predictions, then score the frozen strategies."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import rain73 as rain
from combine73 import RULES, combinations
from metrics72 import paired, rolling, score
from models72 import FRACTION, LEAD, Panel, check_probability, mix

HERE = Path(__file__).resolve().parent
BASE = "half72"
CONTROL = ("linear", BASE, "network72")


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def joined(panel, coast):
    _, ix, j = np.intersect1d(panel.issue, coast.issue, return_indices=True)
    station = coast.subset(j)
    grid = panel.subset(ix)
    np.testing.assert_array_equal(grid.issue, station.issue)
    if (
        not (grid.split == 2).all()
        or (station.split == 1).sum() != 244
        or (station.split == 2).sum() != 570
    ):
        raise ValueError("Wrong station overlap")
    valid = grid.label >= 0
    np.testing.assert_array_equal(station.label[valid], grid.label[valid])
    return ix, station


def ref_predictions(panel, network):
    linear = mix(panel.prob, FRACTION)
    return {"linear": linear, BASE: (linear + network) / 2, "network72": network}


def choose(d, p):
    if not (d.split == 1).all():
        raise ValueError("Selection requires only development issues")
    weights = d.weight[:, None] * (d.y >= 0)
    risk = {
        k: float((((v - (d.y > 0)) ** 2 * weights).sum(0) / weights.sum(0)).mean())
        for k, v in p.items()
    }
    allowed = [k for k in p if k not in CONTROL and k.split(".")[0] != "matched72"]

    def priority(key):
        arm, rule = key.split(".")
        return risk[key], len(rain.ARMS[arm]), RULES.index(rule), arm

    return min(allowed, key=priority), risk


def threshold(y, w, p):
    """Match the inclusive Phase 72 weighted F1 sweep, including its tie order."""
    idx = np.argsort(-p, kind="stable")
    count = np.cumsum(w[idx], dtype=np.int64)
    tp = np.cumsum((w * y)[idx], dtype=np.int64)
    if tp[-1] <= 0 or tp[-1] >= count[-1]:
        raise ValueError("Calibration needs both classes")
    cut = np.r_[p[idx[:-1]] != p[idx[1:]], True]
    f1 = 2 * tp[cut] / (count[cut] + tp[-1])
    return float(p[idx[cut]][f1.argmax()])


def thresholds(d, p):
    if not (d.split == 1).all() or (d.y < 0).any():
        raise ValueError("Need complete calibration data")
    return {
        k: [threshold(y > 0, d.weight, col) for y, col in zip(d.y.T, a.T, strict=True)]
        for k, a in p.items()
    }


def intensity(d, p):
    base = mix(d.mass, FRACTION)
    shares = base[:, :, 1:]
    total = shares.sum(2, keepdims=True)
    if (total <= 0).any():
        raise ValueError("Undefined intensity")
    return {
        k: np.concatenate(
            [(1 - a)[:, :, None], a[:, :, None] * (shares / total)], axis=2
        )
        for k, a in p.items()
    }


def stats(d, p, cuts):
    info, rows = score(d, p, intensity(d, p), cuts, False)
    # Pair with the previous equal blend. The Phase 72 score's delta is against linear.
    keys = list(p)
    y = d.y > 0
    risk = np.stack([(a - y) ** 2 - (p[BASE] - y) ** 2 for a in p.values()], axis=2)
    support, intervals = paired(d, risk)
    info.update(support)
    for j in range(len(LEAD) + 1):
        base = rows[j * len(keys) + keys.index(BASE)]["brier"]
        for i, k in enumerate(keys):
            row = rows[j * len(keys) + i]
            if row["method"] != k:
                raise ValueError("Unexpected score order")
            row["vs_linear"] = row.pop("delta")
            row["vs_half72"] = row["brier"] - base
            row["gain_pct"] = 100 * (base - row["brier"]) / base
            row.update(
                {
                    key: float(a[j, i])
                    for key, a in intervals.items()
                    if j < len(LEAD) or not key.endswith("adjusted")
                }
            )
    return info, rows


def save_predictions(path, d, p):
    n = len(LEAD)
    cols = {
        key: np.repeat(getattr(d, key), n)
        for key in ("issue", "split", "group", "weight", "receipt")
    }
    cols.update(
        lead=np.tile(LEAD, len(d.issue)),
        label=d.y.ravel(),
        now_class=np.repeat(d.label[:, 0], n),
    )
    cols.update({k: a.ravel() for k, a in p.items()})
    pq.write_table(pa.table(cols), path, compression="zstd")


def bank(root):
    data = rain.reference(root.parent / "72")
    raw = Panel(**data)
    active = raw.split > 0
    d = raw.subset(active)
    ix, station = joined(d, Panel.load(root.parent / "72/coast.npz"))
    allkeys = set().union(*rain.ARMS.values())
    fields = {k: v[active] for k, v in rain.features(root, data, allkeys).items()}
    with np.load(root.parent / "72/spatial.npz") as old:
        np.testing.assert_array_equal(old["issue"], raw.issue)
        prev = old["spatial_flow"][active]
    p = ref_predictions(d, prev)
    transfer = ref_predictions(station, prev[ix])
    params = {}
    for name in rain.ARMS:
        with np.load(root / (name + ".npz")) as artifact:
            if (
                str(artifact["source"]) != rain.digest(Path(rain.__file__))
                or artifact["train"] != 4504
            ):
                raise ValueError(f"Mismatched fit for {name}")
            np.testing.assert_array_equal(artifact["issue"], raw.issue)
            network = artifact["p"][active]
        check_probability(network, d.y.shape)
        pred, matched, fit = combinations(d, network, fields, name, (ix, station.prob))
        params.update(fit)
        p.update(pred)
        transfer.update(matched)
        print("Calibrated", name, flush=True)
    valid = d.split == 1
    dev = d.subset(valid)
    cv = {k: v[valid] for k, v in p.items()}
    selected, risk = choose(dev, cv)
    cuts = thresholds(dev, cv)
    write(
        root / "selection.json",
        {
            "selected": selected,
            "validation": risk,
            "thresholds": cuts,
            "coefficients": params,
        },
    )
    save_predictions(root / "grid.parquet", d, p)
    save_predictions(root / "matched.parquet", station, transfer)
    return raw, d, station, p, transfer, selected, cuts


def masked_edges(d, edge):
    # Edge support matters only for the two interpolated fields, so keep it out
    # of the main eligibility mask for all arms.
    labels = d.label.copy()
    labels[:, rain.STEPS] = np.where(edge > 0, -1, d.y)
    return Panel(**{**d.model_dump(), "label": labels})


def compare(root):
    start = time.monotonic()
    raw, d, station, p, transfer, selected, cuts = bank(root)
    print("Frozen development choice", selected, flush=True)
    test = d.split == 2
    with np.load(root / "fields.npz") as fields:
        edge = fields["edges"][raw.split == 2][:, :, rain.STEPS].max(axis=1)
    test_data = d.subset(test)
    supported = masked_edges(test_data, edge)
    info = {}
    records = []
    sets = [
        ("regional", d, p, test),
        ("receipt", d, p, test & d.receipt),
        ("historical", d, p, test & ~d.receipt),
        ("coast", station, transfer, station.split == 2),
        ("frozen", station, transfer, station.split == 1),
        (
            "interior",
            supported,
            {k: v[test] for k, v in p.items()},
            np.ones(test.sum(), bool),
        ),
    ]
    for name, panel, scores, mask in sets:
        subset = panel.subset(mask)
        pred = {k: v[mask] for k, v in scores.items()}
        support, results = stats(subset, pred, cuts)
        info[name] = support
        records.extend({"cohort": name, **r} for r in results)
        if name in ("regional", "receipt"):
            support["rolling"] = rolling(subset, pred)
        print(name, len(subset.issue), len(pred), flush=True)
    expected = json.loads((rain.PREV / "regional.json").read_text())
    prev = {
        (a["cohort"], a["lead"], a["method"]): a["brier"] for a in expected["scores"]
    }
    for row in records:
        if (
            row["cohort"] in ("regional", "receipt", "historical")
            and row["method"] in CONTROL
        ):
            key = {"linear": "linear", BASE: "half", "network72": "spatial_flow"}[
                row["method"]
            ]
            np.testing.assert_allclose(
                row["brier"], prev[row["cohort"], row["lead"], key], rtol=0, atol=1e-12
            )
    write(root / "coverage.json", info)
    with (root / "scores.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    with (root / "scores.csv.gz").open("wb") as stream:
        stream.write(gzip.compress((root / "scores.csv").read_bytes(), mtime=0))
    print("Finished", round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    compare(parser.parse_args().root)
