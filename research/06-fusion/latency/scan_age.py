"""Compare a clock-aware forecast with the same model ignoring radar scan age."""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "joined"))
from bank import CENTRAL, DIRS
from confirm import dayno


def weighted_csi(counts):
    hits, union = counts.T
    if min(union) == 0:
        return np.nan
    return np.dot([0.6, 0.4], hits / union)


def evaluate(prefix, age):
    target = prefix + "notice" + str(15 + age)
    issued = prefix + "only15"
    index = lambda key: set(json.loads((DIRS[key] / "index.json").read_text()))
    paired = sorted(index(issued) & index(target))
    days = 42 if prefix else 56
    totals = np.zeros((2, days, 2, 2), dtype=int)
    for stamp in paired:
        with np.load(DIRS[issued] / (stamp + ".npz")) as earlier, np.load(DIRS[target] / (stamp + ".npz")) as later:
            if not np.array_equal(earlier["past"], later["past"]):
                raise ValueError(f"Radar inputs differ at {stamp}")
            truth = later["truth"][0].astype(bool)
            for i, model in enumerate((earlier, later)):
                prediction = model["combined"][0] >= model["cutoff"][0]
                for j, region in enumerate((CENTRAL, ~CENTRAL)):
                    totals[i, dayno(target, stamp), j] += [
                        (prediction & truth & region).sum(), ((prediction | truth) & region).sum()
                    ]
    scores = [weighted_csi(t.sum(0)) for t in totals]
    rng = np.random.default_rng(42)
    blocks = totals.reshape(2, days // 2, 2, 2, 2).sum(2)
    diffs = []
    for ix in rng.integers(days // 2, size=(2000, days // 2)):
        a, b = blocks[:, ix].sum(1)
        diffs.append(weighted_csi(b) - weighted_csi(a))
    return dict(scan_age=age, cases=len(paired), ignoring_age=scores[0], aligned=scores[1],
                difference=scores[1]-scores[0], interval=np.nanquantile(diffs, [.025,.975]).tolist())


if __name__ == "__main__":
    result = {split or "first": [evaluate(split, age) for age in (5, 10)] for split in ("", "second_")}
    (HERE/"results.json").write_text(json.dumps(result, indent=2, allow_nan=False))
