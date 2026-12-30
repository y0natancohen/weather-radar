"""Exploratory paired checks of two fixed blends and their transfer to matched Coast."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from metrics72 import paired
from models72 import FRACTION, Panel, mix


def comparison(d, reference, other):
    wet = d.y > 0
    weight = d.weight[:, None] * (d.y >= 0)
    losses = (np.stack([reference, other], axis=-1) - wet[:, :, None]) ** 2
    mean = ((losses * weight[:, :, None]).sum(0) / weight.sum(0)[:, None]).mean(0)
    metadata, stats = paired(d, losses[:, :, 1:] - losses[:, :, :1])
    return {
        **metadata,
        "n": len(d.issue),
        "reference": mean[0],
        "candidate": mean[1],
        "difference": mean[1] - mean[0],
        **{k: v[-1, 0] for k, v in stats.items() if not k.endswith("adjusted")},
    }


def run(root):
    data = Panel.load(root / "regional.npz")
    coast = Panel.load(root / "coast.npz")
    with np.load(root / "spatial.npz") as spatial:
        np.testing.assert_array_equal(spatial["issue"], data.issue)
        p = spatial["spatial_flow"]
    config = json.loads((root / "regional.json").read_text())["fit"]
    if config["single"] != "spatial_flow":
        raise ValueError("Unexpected validation selection")
    ratio = config["exploratory_global"]
    test = data.split == 2
    linear = mix(data.prob[test], FRACTION)
    result = {
        "regional_half_vs_fitted": comparison(
            data.subset(test),
            (linear + p[test]) / 2,
            (1 - ratio) * linear + ratio * p[test],
        )
    }
    for key, mask in (("benchmark", coast.split == 1), ("receipt", coast.split == 2)):
        _, i, j = np.intersect1d(
            data.issue[test], coast.issue[mask], return_indices=True
        )
        matched = coast.subset(mask).subset(j)
        regional = data.subset(test).subset(i)
        np.testing.assert_array_equal(matched.issue, regional.issue)
        observed = regional.y >= 0
        np.testing.assert_array_equal(matched.y[observed], regional.y[observed])
        p_matched = mix(matched.prob, FRACTION)
        for name, w in (("half", 0.5), ("fitted", ratio)):
            result[key + "_" + name] = comparison(
                matched, p_matched, p_matched * (1 - w) + p[test][i] * w
            )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    result = run(args.root)
    (args.root / "transfer.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    for name, row in result.items():
        print(name, row)
