"""Separate calibration, feature, projection age and station effects at the Coast gauge."""

import argparse
import csv
import gzip
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from runpy import run_path

import gridblur
import motion
import numpy as np
import transfer
from panel59 import LEADS, ROOT, minute, nowcast
from scipy.special import softmax

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "research/57-now"))
from fit import fit, sample
from rain_target import TARGET, labels


def gauge(issues):
    start = issues.min() - 1440
    mm = np.full(issues.max() - start + 1501, np.nan)
    with gzip.open(ROOT / "research/32-maximum/gauge.csv.gz", "rt") as f:
        for row in csv.DictReader(f):
            i = minute(row["target"]) - start
            if 0 <= i < len(mm):
                mm[i] = float(row["mm"])
    index = issues[:, None] + np.array([0, *LEADS]) - start
    y = labels(mm, index.ravel()).reshape(index.shape)
    if (y < 0).any():
        raise ValueError("Incomplete verification window")
    return y, mm, index


def coverage_fit(fields):
    g, r, p, y, w, train = sample()
    x = nowcast.features(g, r, p)[:, :2]
    b = fit(x[train], np.eye(5)[y[train]], w[train])
    return 1 - softmax(nowcast.features(*fields[:, 0].T)[:, :2] @ b, axis=1)[:, 0]


def metrics(y, models):
    def loss(p):
        hit = p > 0.5
        return {
            "brier": float(np.mean((p - y) ** 2)),
            "mean": float(p.mean()),
            "detections": int((hit & y).sum()),
            "false_alarms": int((hit & ~y).sum()),
        }

    return {
        "n": len(y),
        "wet": int(y.sum()),
        "scores": {k: loss(v) for k, v in models.items()},
    }


def evaluate(path):
    with np.load(path) as d:
        mask = d["split"] == "eval"
        a = {k: d[k][mask] for k in d.files}
    t = a["issue"]
    classes, mm, idx = gauge(t)
    y = classes > 0
    np.testing.assert_array_equal(y[:, 1:], a["truth"])
    avg = gridblur.smooth(a["patches"], np.column_stack([a["p57"], a["p58"]]))
    x, center, _ = motion.signals(a["patches"], a["velocity"])
    base = a["p51"]
    fixed = transfer.predict(x["displacement"], base, np.ones(1))
    weights = json.loads((HERE / "transfer.json").read_text())["models"][
        transfer.PRIMARY
    ]["weights"]
    direct = transfer.predict(
        transfer.features(a["fields"], base)[transfer.PRIMARY],
        base,
        np.asarray(weights),
    )
    hybrid = fixed.copy()
    hybrid[:, 0] = 0.75 * base[:, 0] + 0.25 * avg[:, 1]
    now = {
        "old_now": a["old_now"],
        "coverage": coverage_fit(a["fields"]),
        "p57": a["p57"],
        "p59": a["p59"],
        "average": avg[:, 0],
    }
    future = {
        k: a[k]
        for k in (
            "grid",
            "coverage",
            "echo",
            "echo_local",
            "p58",
            "p43",
            "p47",
            "p49",
            "p51",
        )
    }
    future.update(average=avg[:, 1:], direct=direct, fixed=fixed, hybrid=hybrid)
    out = {
        "target_id": TARGET,
        "class_counts": [np.bincount(v, minlength=5).tolist() for v in classes.T],
        "now": metrics(y[:, 0], now),
        "future": {},
        "same_target": {},
        "transitions": {},
        "examples": [],
    }
    # The benchmark already imports a different module named replay.
    storm_ids = run_path(str(ROOT / "research/58-future/replay.py"))["storm_ids"]
    wet = y[:, 1:]
    storms = storm_ids(mm, idx[:, 1:][wet])
    out["wet_storms"] = []
    for event in np.unique(storms):
        sel = storms == event
        out["wet_storms"].append(
            {
                "pairs": int(sel.sum()),
                "mean_wet_brier": {
                    k: float(((future[k][wet][sel] - 1) ** 2).mean())
                    for k in ("p51", "fixed", "hybrid")
                },
            }
        )
    lookup = {stamp: i for i, stamp in enumerate(t)}
    for j, h in enumerate(LEADS):
        forecasts = {k: v[:, j] for k, v in future.items()}
        wet = y[:, j + 1]
        out["future"][h] = metrics(wet, forecasts)
        early, later = np.array(
            [(i, lookup[s + h]) for i, s in enumerate(t) if s + h in lookup]
        ).T
        np.testing.assert_array_equal(classes[early, j + 1], classes[later, 0])
        same = {
            "issued_grid_formula": a["grid"][early, j],
            "coast": base[early, j],
            "hybrid": hybrid[early, j],
            "p58": a["p58"][early, j],
            "p57_at_long_projection": center[early, j],
            "later_p57": a["p57"][later],
            "later_old_now": a["old_now"][later],
        }
        out["same_target"][h] = metrics(wet[early], same)
        out["transitions"][h] = {}
        for start, end, name in [
            (0, 1, "dry_wet"),
            (1, 0, "wet_dry"),
            (1, 1, "wet_wet"),
            (0, 0, "dry_dry"),
        ]:
            sel = (y[:, 0] == start) & (wet == end)
            out["transitions"][h][name] = metrics(
                wet[sel],
                {
                    k: forecasts[k][sel]
                    for k in ("p51", "direct", "fixed", "hybrid", "p58", "average")
                },
            )
    for date in (
        "12-02 05:15",
        "12-03 04:15",
        "12-03 05:30",
        "12-04 05:20",
        "12-06 18:30",
    ):
        stamp = datetime.fromisoformat("2026-" + date).replace(tzinfo=UTC)
        i = lookup[int(stamp.timestamp() // 60)]
        out["examples"].append(
            {
                "utc": stamp.isoformat(),
                "mm": [round(float(mm[k - 2 : k + 3].sum()), 3) for k in idx[i]],
                "now": float(a["p57"][i]),
                "future": {k: v[i].tolist() for k, v in future.items()},
            }
        )
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.panel), indent=2, allow_nan=False))
