"""Exploratory control using all available training issues for physics-only inputs."""

from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
import rain73 as rain
from combine73 import combinations
from evaluate73 import Panel, choose, ref_predictions, stats, thresholds, write


def run(root, patches):
    data = rain.reference(root.parent / "72")
    d = Panel(**data)
    active = d.split > 0
    if (d.split == 0).sum() != 5460:
        raise ValueError("Wrong full training count")
    a = d.subset(active)
    ctx = rain.context(data, patches)
    names = [
        k
        for k, inputs in rain.ARMS.items()
        if not {"dense", "frozen"}.intersection(inputs)
    ]
    fields = rain.features(
        root, data, set().union(*(rain.ARMS[name] for name in names))
    )
    subset = {k: v[active] for k, v in fields.items()}
    with np.load(root.parent / "72/spatial.npz") as old:
        np.testing.assert_array_equal(d.issue, old["issue"])
        prev = old["spatial_flow"]
    p = ref_predictions(a, prev[active])
    for name in names:
        features = np.concatenate(
            [ctx, *(np.sqrt(fields[k][:, rain.STEPS]) for k in rain.ARMS[name])],
            axis=-1,
        )
        path = root / ("full-" + name + ".npz")
        digest = hashlib.sha256(
            features.tobytes()
            + d.label.tobytes()
            + d.weight.tobytes()
            + d.split.tobytes()
            + rain.digest(Path(rain.__file__)).encode()
        ).hexdigest()
        if not path.exists():
            weights = rain.estimate(features, data)
            np.savez(path, digest=digest, **weights)
        with np.load(path) as fit:
            if str(fit["digest"]) != digest:
                raise ValueError("Stale training cache")
            net = rain.infer(features, fit)
        if name == "matched72":
            print("Control max difference", abs(net - prev).max(), flush=True)
            np.testing.assert_allclose(net, prev, rtol=0, atol=1e-8)
        p.update(combinations(a, net[active], subset, name)[0])
        print(name, flush=True)
    cal = a.split == 1
    cv = {k: v[cal] for k, v in p.items()}
    selected, risk = choose(a.subset(cal), cv)
    write(root / "history.json", {"selected": selected, "validation": risk})
    cuts = thresholds(a.subset(cal), cv)
    rows = []
    for group, mask in [
        ("regional", ~cal),
        ("receipt", ~cal & a.receipt),
        ("historical", ~cal & ~a.receipt),
    ]:
        _, records = stats(a.subset(mask), {k: v[mask] for k, v in p.items()}, cuts)
        rows.extend({"cohort": group, **record} for record in records)
    with (root / "history.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(selected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("patches", type=Path)
    args = parser.parse_args()
    run(args.root, args.patches)
