"""Fit a point probability at individual, non-five-minute target times."""

import csv
import gzip
import json
import math
from collections import defaultdict
from datetime import UTC, datetime, timedelta
from functools import lru_cache

import numpy as np
from panels import HERE, TZ, MIN
from tournament import fit_one, predict, spec, gauge
from judge_point import gain_intervals, DATES

LOCK = HERE / "phase-model-lock.json"
NAMES = [
    "interpolated_champion",
    "phase_radar",
    "phase_gauge",
    "phase_spatial_gauge",
    "phase_inland",
]
COLUMNS = [
    [],
    ["growth"],
    ["growth", "tip_rate", "tip_amount", "tip_recency"],
    ["growth", "spatial", "max5", "lag5", "tip_rate", "tip_amount", "tip_recency"],
    [
        "growth",
        "spatial",
        "max5",
        "lag5",
        "tip_rate",
        "tip_amount",
        "tip_recency",
        "inland_has_recent_tip",
        "inland_tip_amount",
    ],
]


@lru_cache(maxsize=5)
def inland_minutes(split):
    from second_station import inland_observations

    return inland_observations((split,))


def dataset(split):
    weights = json.loads((HERE / (split + "-design.json")).read_text())["weights"]
    scans = defaultdict(dict)
    with gzip.open(HERE / (split + "-features.csv.gz"), "rt") as f:
        for r in csv.DictReader(f):
            m = int(r["scan_lead"])
            if m in (20, 25, 35):
                scans[r["scan"]][m] = r
    result = []
    for stamp, radar in scans.items():
        if set(radar) != {20, 25, 35}:
            raise ValueError(stamp)
        t = datetime.strptime(stamp, "%Y%m%d%H%M").replace(tzinfo=TZ).astimezone(UTC)
        old = [gauge().get(t - i * MIN) for i in range(30, 90)]
        recent = {}
        if None not in old:
            positive = [i for i, v in enumerate(old) if v > 0]
            recent = dict(
                tip_rate=len(positive) / 60,
                tip_amount=sum(old),
                tip_recency=positive[0] if positive else 60,
            )
        else:
            recent = dict(tip_rate=np.nan, tip_amount=np.nan, tip_recency=np.nan)
        # A confirming 10-minute total may end after its minute; allow an extra 10 minutes of latency.
        inland = [inland_minutes(split).get(t - i * MIN) for i in range(40, 100)]
        recent["inland_has_recent_tip"] = (
            float(any(inland)) if None not in inland else np.nan
        )
        recent["inland_tip_amount"] = sum(inland) if None not in inland else np.nan
        for delta in (-2, -1, 0, 1, 2):
            lead = 25 + delta
            target = t + lead * MIN
            if target not in gauge():
                continue
            features = {
                k: float(
                    np.interp(
                        lead, [20, 25, 35], [float(radar[m][k]) for m in (20, 25, 35)]
                    )
                )
                for k in ("growth", "spatial", "max5", "lag5")
            }
            result.append(
                dict(
                    day=target.astimezone(TZ).date(),
                    scan=stamp,
                    split=split,
                    phase=delta,
                    age=10,
                    horizon=15,
                    lead=lead,
                    y=int(gauge()[target] > 0),
                    w=weights[stamp],
                    features=features | recent,
                )
            )
    return result


def metrics(rows, prob, base):
    w = np.array([r["w"] for r in rows], float)
    y = np.array([r["y"] for r in rows])
    score = np.average((y - prob) ** 2, weights=w)
    control = np.average((y - base) ** 2, weights=w)
    return dict(
        n=len(rows),
        wet=int(y.sum()),
        brier=score,
        baseline=control,
        skill=1 - score / control,
    )


def intervals(rows, p, q):
    season = {}
    for r, a, b in zip(rows, p, q):
        split = r["split"]
        start, end = map(datetime.fromisoformat, DATES[split])
        if split not in season:
            season[split] = np.zeros((math.ceil((end - start).days / 2), 4))
        ix = (r["day"] - start.date()).days // 2
        d = r["w"] * (a - r["y"]) ** 2
        e = r["w"] * (b - r["y"]) ** 2
        season[split][ix] += [r["w"], d, d, e]
    return gain_intervals(list(season.values()))["reference"]


def main():
    original = json.loads((HERE / "lock.json").read_text())["finalist"]
    assert original["spec"]["columns"] == ["growth"]
    train = dataset("train_old") + dataset("train")
    sel = dataset("selection")
    ref = predict(sel, original)
    models = {NAMES[0]: original}
    stats = {NAMES[0]: metrics(sel, ref, ref)}
    for name, cols in zip(NAMES[1:], COLUMNS[1:]):
        s = spec(name, cols)
        # Five phase labels per scan share most weather information; preserve one scan's fitting weight.
        s["penalty"] = 1.5
        model = {"spec": s, "maps": {"10/15": fit_one(train, s)}}
        models[name] = model
        stats[name] = metrics(sel, predict(sel, model), ref)
    winner = min(stats, key=lambda k: stats[k]["brier"])
    frozen = dict(
        winner=winner,
        selection=stats,
        model=models[winner],
        at=datetime.now(UTC).isoformat(),
    )
    LOCK.write_text(json.dumps(frozen, indent=1, allow_nan=False))
    # The model is fixed before reading confirmation labels. Each row represents a separate timestamp query.
    groups = {k: dataset(k) for k in ("february", "november")}
    groups["pooled"] = groups["february"] + groups["november"]
    results = {}
    for key, rows in groups.items():
        base = predict(rows, original)
        p = predict(rows, frozen["model"])
        results[key] = dict(
            overall=metrics(rows, p, base), interval=intervals(rows, base, p), phases={}
        )
        for d in range(-2, 3):
            ix = [j for j, r in enumerate(rows) if r["phase"] == d]
            results[key]["phases"][d] = metrics([rows[j] for j in ix], p[ix], base[ix])
    (HERE / "phase-model-results.json").write_text(
        json.dumps(results, indent=1, allow_nan=False)
    )
    print(winner, [(k, v["overall"]["skill"]) for k, v in results.items()])


if __name__ == "__main__":
    main()
