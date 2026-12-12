# Reproduce the evaluation

From the repository root, restore the research script with the command below, then follow the command in the findings. The script is included verbatim for audit.

~~~sh
sed -n '/^```python$/,/^```$/p' research/52-coast-regime/REPLAY.md | sed '1d;$d' > research/52-coast-regime/run.py
~~~

```python
"""Replay the registered Coast regime selector on the frozen Phase 51 schedule."""

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "51-coast-aux-replay"))
import replay

LEADS = replay.LEADS
SPLITS = ("test", "city")


def official_network(cache, readings):
    with np.load(cache / "47/panel.npz") as archive:
        data = dict(archive)
    stations = [list(data["names"]).index(name) for name in replay.CORE]
    for key in ("rain", "surface", "radar", "ir"):
        data[key] = data[key][:, stations].copy()
    for key in ("names", "steps", "xy"):
        data[key] = data[key][stations]
    # These channels have no corresponding production station observations.
    data["surface"][:, [0, 2, 3, 4], 4] = np.nan
    data["surface"][:, 1, 3] = np.nan
    for t in range(replay.minute("2026-12-06"), replay.minute("2026-12-09"), 5):
        values = [readings.get(k) for k in range(t - 4, t + 1)]
        if None not in values:
            data["rain"][replay.index(t), 0] = sum(values)
    return replay.Network(data)


def regime(net, readings, issue):
    t = replay.index(issue)
    radar = net.data["radar"][[t - 4, t - 2], 0, 3]
    coast = [readings.get(k) for k in range(issue - 34, issue - 19)]
    peers = net.history[t - 6, 1:, 1]
    if not np.isfinite(radar).all() or None in coast or np.isfinite(peers).sum() < 2:
        return "missing"
    votes = [radar[1] > radar[0], max(coast) > 0, (peers > 0).sum() >= 2]
    return "phase51" if sum(votes) >= 2 else "fixed49"


def verification_state(readings, target, observed):
    current = [readings.get(t) for t in range(target - 4, target + 6)]
    if None in current or int(max(current) > 0) != observed:
        raise ValueError("Target differs from the complete ten-minute Coast label")
    previous = [readings.get(t) for t in range(target - 9, target + 1)]
    if None in previous:
        return "unknown"
    if observed:
        return "continuing_wet" if max(previous) > 0 else "onset"
    return "cessation" if max(previous) > 0 else "continuing_dry"


def outputs(cache):
    cases = replay.load_cases(cache)
    _, _, readings = replay.gauge_series(cache / "48/e10/coast-20261206-09.json")
    references = replay.references(cache, readings)
    net = official_network(cache, readings)
    anchor, blend = replay.coast_binary.load_model(), replay.coast_blend.load_model()
    fit = json.loads((replay.HERE / "fit.json").read_text())
    rows = []
    for split in SPLITS:
        production = replay.forecasts(cases[split], fit)["unshrunk"]
        for lead in LEADS:
            subset = [
                (r, p)
                for r, p in zip(cases[split], production, strict=True)
                if r[1] == lead
            ]
            ids = np.array([replay.index(r[0] // 60) for r, _ in subset])
            for (row, p51), packet in zip(
                subset, replay.packets(net, ids, lead), strict=True
            ):
                issue, _, y, active = row[:4]
                t = issue // 60
                reference, ref_active, ref_y = references[split][t, lead]
                if (ref_active, ref_y) != (active, y):
                    raise ValueError("Fixed blend and Phase 51 forecast keys disagree")
                fixed = reference
                route = "quiet"
                if active:
                    features = {
                        k: v
                        for k, v in packet["features"].items()
                        if not k.startswith(replay.PREFIX)
                    }
                    views = replay.coast_blend.prepare_views(
                        anchor["fields"], features, lead, packet["subsets"]
                    )
                    experts = replay.coast_blend.expert_predictions(blend, views)
                    group_mean = np.mean(
                        [
                            np.mean([experts[k] for k in group])
                            for group in blend["groups"]
                        ]
                    )
                    p47 = replay.coast_binary.predict(
                        anchor, lead, reference, True, features
                    )["wet_probability"]
                    fixed = 0.75 * p47 + 0.25 * group_mean
                    route = regime(net, readings, t)
                rows.append(
                    (
                        split,
                        issue,
                        lead,
                        y,
                        route,
                        verification_state(readings, t + lead, y),
                        p51,
                        fixed,
                        (p51 + fixed) / 2,
                        fixed if route == "fixed49" else p51,
                    )
                )
    return np.array(
        rows,
        dtype=[
            ("split", "U4"),
            ("issue", "i8"),
            ("lead", "i2"),
            ("y", "?"),
            ("route", "U8"),
            ("state", "U18"),
            *[(name, "f8") for name in ARMS],
        ],
    )


ARMS = ("phase51", "fixed49", "unconditional", "regime")


def confusion(y, p):
    call = p >= 0.30
    return {
        k: int(v.sum())
        for k, v in (
            ("hits", y & call),
            ("false_alarms", ~y & call),
            ("misses", y & ~call),
            ("correct_dry", ~y & ~call),
        )
    }


def matched_detection(y, p, budget):
    levels, groups = np.unique(p, return_inverse=True)
    dry = np.cumsum(np.bincount(groups[~y], minlength=len(levels))[::-1])
    wet = np.cumsum(np.bincount(groups[y], minlength=len(levels))[::-1])
    eligible = np.flatnonzero(dry <= budget)
    if not len(eligible):
        return {"hits": 0, "false_alarms": 0, "threshold": None}
    i = eligible[-1]
    return {
        "hits": int(wet[i]),
        "false_alarms": int(dry[i]),
        "threshold": float(levels[::-1][i]),
    }


def evaluate(rows):
    cells = [rows[rows["lead"] == h] for h in LEADS]
    y60 = cells[-1]["y"]
    fp_budget = confusion(y60, cells[-1]["phase51"])["false_alarms"]
    report = {}
    for arm in ARMS:
        by_lead = {}
        for h, cell in zip(LEADS, cells, strict=True):
            y, p = cell["y"], cell[arm]
            loss = (p - y) ** 2
            if not np.all(np.isfinite(p) & (0 <= p) & (p <= 1)):
                raise ValueError("Invalid forecast probability")
            by_lead[h] = dict(
                brier=float(loss.mean()),
                cases=len(y),
                wet=int(y.sum()),
                **confusion(y, p),
            )
        report[arm] = dict(
            by_lead=by_lead,
            brier=float(np.mean([m["brier"] for m in by_lead.values()])),
            at_60_fp_budget=matched_detection(y60, cells[-1][arm], fp_budget),
        )
        report[arm]["states_60"] = {}
        for state in np.unique(cells[-1]["state"]):
            m = cells[-1]["state"] == state
            report[arm]["states_60"][state] = dict(
                cases=int(m.sum()), calls=int((cells[-1][arm][m] >= 0.30).sum())
            )
    return report


def paired_interval(rows):
    dates = rows["issue"] // 86400
    unique = np.unique(dates)
    counts = np.zeros((len(unique), len(LEADS)))
    differences = np.zeros_like(counts)
    for i, d in enumerate(unique):
        for j, h in enumerate(LEADS):
            sub = rows[(dates == d) & (rows["lead"] == h)]
            counts[i, j] = len(sub)
            differences[i, j] = np.sum(
                (sub["phase51"] - sub["y"]) ** 2 - (sub["regime"] - sub["y"]) ** 2
            )
    pick = np.random.default_rng(5201).integers(len(unique), size=(3000, len(unique)))
    n = counts[pick].sum(axis=1)
    valid = np.all(n > 0, axis=1)
    gains = differences[pick].sum(axis=1)[valid] / n[valid]
    return {
        "dates": len(unique),
        "valid_draws": int(valid.sum()),
        "overall_gain_95": np.quantile(gains.mean(axis=1), [0.025, 0.975]).tolist(),
        "by_lead_gain_95": {
            h: np.quantile(g, [0.025, 0.975]).tolist()
            for h, g in zip(LEADS, gains.T, strict=True)
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=HERE / "scores.json")
    args = parser.parse_args()
    rows = outputs(args.cache)
    result = {"periods": {}}
    published = json.loads((replay.HERE / "scores.json").read_text())
    panel_counts = json.loads(
        (HERE.parent / "49-coast-combinations/scores.json").read_text()
    )["periods"]
    for split in (*SPLITS, "confirmation"):
        subset = rows if split == "confirmation" else rows[rows["split"] == split]
        scores = evaluate(subset)
        np.testing.assert_allclose(
            scores["phase51"]["brier"],
            published[split]["all"]["brier"]["unshrunk"],
            rtol=0,
            atol=1e-12,
        )
        source_splits = SPLITS if split == "confirmation" else (split,)
        labeled = sum(panel_counts[k]["counts"]["labeled"] for k in source_splits)
        result["periods"][split] = {
            "scores": scores,
            "routes": dict(Counter(subset["route"])),
            "paired": paired_interval(subset),
            "gauge_labeled": labeled,
            "matched": len(subset),
        }
    metrics = result["periods"]["confirmation"]["scores"]
    beats_controls = all(
        metrics["regime"]["brier"] < metrics[k]["brier"] for k in ARMS[:-1]
    )
    detects_more = (
        metrics["regime"]["at_60_fp_budget"]["hits"]
        > metrics["phase51"]["at_60_fp_budget"]["hits"]
    )
    result["decision"] = {
        "beats_controls": beats_controls,
        "detects_more": detects_more,
        "verdict": "advance_to_fresh_storm_trial"
        if beats_controls and detects_more
        else "retain_phase51",
    }
    inputs = [
        args.cache / name
        for name in (
            "47/panel.npz",
            "48/e10/coast-20261206-09.json",
            "49/reference-spring.npz",
            "49/reference-city.npz",
            "49/experts-spring.npz",
            "49/experts-test.npz",
            "49/experts-city.npz",
        )
    ]
    inputs += [
        HERE / "PROTOCOL.md",
        HERE / "run.py",
        replay.HERE / "fit.json",
        replay.coast_blend.FIT,
        replay.coast_binary.FIT,
        HERE.parent / "32-maximum/gauge.csv.gz",
        HERE.parent / "32-maximum/pairs.csv.gz",
    ]
    result["sha256"] = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in inputs
    }
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
```
