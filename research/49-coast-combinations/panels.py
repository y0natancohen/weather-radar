"""Join the historical forecasts by UTC issue and lead, then apply the serving champion."""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CACHE = ROOT / ".radar-week/49"
sys.path.insert(0, str(HERE.parent / "48-source-roles"))
import e10
from common import CLOCK, Network, assemble
from panel import aligned_sum, index, minute

sys.path.insert(0, str(ROOT / "serving"))
import coast_binary


def direct(fit, features, fields, rows, reference, active):
    if list(fields) != fit["fields"]:
        raise ValueError("Feature order differs from promoted fit")
    weather = [(i, n) for i, n in enumerate(fields) if not n.startswith("base_")]
    return np.asarray(
        [
            coast_binary.predict(
                fit,
                int(r[2]),
                float(p),
                bool(a),
                {n: float(x[i]) for i, n in weather if np.isfinite(x[i])} if a else {},
            )["wet_probability"]
            for x, r, p, a in zip(features, rows, reference, active, strict=True)
        ]
    )


def indices(keys):
    table = {tuple(k): i for i, k in enumerate(keys)}
    if len(table) != len(keys):
        raise ValueError("Duplicate issue+lead at Coast")
    return table


def load_panel(split, refpath, net=None):
    net = Network() if net is None else net
    coast = net.sites.index("coast")
    if split == "city":
        e10.update_coast(net)
        net.labels[coast, 10] = aligned_sum(net.data["rain"][:, coast], 5, 10)
    features, fields, r = assemble(net, split, [coast], (), "full")
    if split == "city":
        keep = r[:, 0] + (r[:, 2] + 5) // 5 < index(minute(e10.EVALUATION_END))
        features, r = features[keep], r[keep]
    with np.load(CACHE / f"experts-{split}.npz", allow_pickle=False) as experts:
        rows = experts["rows"]
        np.testing.assert_array_equal(r[:, :4], rows[:, :4])
        forecasts = {k: experts[k] for k in experts.files if k != "rows"}
    with np.load(refpath, allow_pickle=False) as ref:
        tag = {"select": "selection", "test": "confirmation"}.get(split, split)
        eligible = np.flatnonzero(ref["split"] == tag)
        if not len(eligible):
            raise ValueError(f"No phase 43 forecasts for {split}")
        refindex = indices(
            np.column_stack((ref["issue"][eligible], ref["lead"][eligible]))
        )
        xy = np.column_stack((CLOCK[r[:, 0]] * 60, r[:, 2]))
        indices(xy)
        pairs = [
            (i, eligible[refindex[tuple(key)]])
            for i, key in enumerate(xy)
            if tuple(key) in refindex
        ]
        if not pairs:
            raise ValueError(f"No matched forecast for {split}")
        i, j = np.transpose(pairs)
        np.testing.assert_equal(ref["y"][j] > 0, r[i, 3])
        base = 1 - ref["reference"][j, 0]
        active = ref["active"][j].astype(bool)
    rows = r[i].copy()
    rows[:, 4] = active
    rows[:, 5] = 1
    champion = direct(
        coast_binary.load_model(), features[i], fields, rows, base, active
    )
    result = {
        "rows": rows,
        "base": base,
        "champion": champion,
        "active": active,
        "expert": {k: p[i] for k, p in forecasts.items()},
        "counts": {
            "labeled": len(r),
            "reference": len(eligible),
            "paired": len(rows),
            "active": int(active.sum()),
        },
    }
    for name, p in result["expert"].items():
        if p.shape != base.shape or not np.all(np.isfinite(p) & (p >= 0) & (p <= 1)):
            raise ValueError(f"Invalid expert predictions {name}")
    return result
