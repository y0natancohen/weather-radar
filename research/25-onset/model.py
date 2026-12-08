"""Test whether later projections from an offshore storm can anticipate a missed +15 minute."""
import csv
import gzip
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
R = HERE.parent
sys.path.insert(0, str(R / "21-long"))
import upstream

g = upstream.g
ARMS = ("late_projection", "offshore_coverage", "offshore_intensity", "offshore_dominance")
KEYS = ("growth10", "growth25", "growth35", "growth40", "live25", "west", "east", "core")


def fixed(split, obs, sectors):
    weights = json.loads((upstream.POINT / f"{split}-design.json").read_text())["weights"]
    values = {}
    with gzip.open(upstream.POINT / f"{split}-features.csv.gz", "rt") as stream:
        for record in csv.DictReader(stream):
            row = values.setdefault(record["scan"], {})
            lead = int(record["scan_lead"])
            if lead in (10, 25, 35, 40):
                row[f"growth{lead}"] = float(record["growth"])
            if lead == 25:
                row["live25"] = float(record["live"])
    for scan, row in values.items():
        row["west"], row["east"], row["core"] = sectors[scan]
    return [case(scan, row, weights[scan], obs) for scan, row in values.items()]


def case(scan, raw, weight, obs):
    y = int(obs[g.issue_time(scan) + 15*g.MINUTE] > 0)
    x = {k: float(raw[k]) for k in KEYS}
    return dict(scan=scan, horizon=15, y=y, w=weight, growth=x["growth25"], live=x["live25"], **x)


def dense(period):
    source = {"winter": "13-winter", "january": "16-forward", "february": "07-point", "march": "16-forward"}[period]
    obs = g.load_minutes(cache=R / source / "cache/gauge")
    with gzip.open(R / f"21-long/{period}-raw.csv.gz", "rt") as stream:
        rows = [case(r["scan"], r, 1., obs) for r in csv.DictReader(stream)
                if r["horizon"] == "30" and r.get("supported", "1") == "1" and r["y"] != ""
                and g.issue_time(r["scan"])+15*g.MINUTE in obs]
    if len(set(r["scan"] for r in rows)) != len(rows):
        raise ValueError("Repeated dense query")
    return rows, obs


def inputs(rows):
    p = g.base(rows, "finalist")
    later = np.mean([g.base([dict(r, growth=r[k]) for r in rows], "finalist")
                     for k in ("growth35", "growth40")], axis=0)
    # Only early-arrival misses are targeted. Suppress the correction behind a departing echo.
    active = np.array([r["growth10"] <= r["growth25"] for r in rows])
    potential = active * np.maximum(0, later-p)
    west, east, core = np.array([[r[k] for r in rows] for k in ("west","east","core")])
    return p, dict(late_projection=potential, offshore_coverage=potential*np.sqrt(west),
                   offshore_intensity=potential*np.sqrt(core),
                   offshore_dominance=potential*np.maximum(0, west-east))


def fit(rows, p, delta):
    w = np.array([r["w"] for r in rows], dtype=float)
    w /= w.sum()
    residual = np.array([r["y"] for r in rows]) - p
    return float(np.clip((w*delta)@residual / ((w*delta)@delta + .00003), 0, 1))


def evaluate(rows, obs, lock):
    p, arms = inputs(rows)
    q = p + arms[lock["arm"]] * lock["weight"]
    metrics = g.evaluate(rows, dict(growth=p, live=g.base(rows,"reference"), challenger=q),
                         np.ones(len(rows), dtype=bool), obs)
    changed = q>p+1e-8
    metrics["raised"] = int(changed.sum())
    metrics["raised_wet"] = sum(r["y"] for r, flag in zip(rows,changed) if flag)
    forced = p + .25 * arms[lock["arm"]]
    diagnostics = g.evaluate(rows, dict(growth=p, live=g.base(rows,"reference"), challenger=forced),
                             np.ones(len(rows), dtype=bool), obs)
    moved = forced > p + .001
    y = np.asarray([r["y"] for r in rows])
    diagnostics["raised_at_least_tenth_point"] = int(moved.sum())
    diagnostics["wet_among_raised"] = int(y[moved].sum())
    arrivals = {}
    for index in np.flatnonzero(moved & (y == 0)):
        t = g.issue_time(rows[index]["scan"]) + 15*g.MINUTE
        after = [obs.get(t + j*g.MINUTE) for j in range(1,16)]
        group = "later_rain" if any(x is not None and x > 0 for x in after) else "dry_next_15" if None not in after else "unknown"
        arrivals[group] = arrivals.get(group,0) + 1
    diagnostics["when_raised_but_dry"] = arrivals
    metrics["fixed_quarter_diagnostic"] = diagnostics
    return metrics


def main():
    obs = g.load_minutes(upstream.POINT/"cache/gauge")
    sectors = upstream.extract()
    old, recent = [fixed(s, obs, sectors) for s in ("train_old", "train")]
    a, da = inputs(old)
    b, db = inputs(recent)
    scores = {k:g.brier(recent,b+db[k]*fit(old,a,da[k])) for k in ARMS}
    arm = min(scores,key=scores.__getitem__)
    p, combined = inputs(old+recent)
    lock = dict(arm=arm, weight=fit(old+recent,p,combined[arm]), validation=scores, growth=g.brier(recent,b))
    dest = HERE/"model-lock.json"
    if dest.exists() and json.loads(dest.read_text()) != lock:
        raise ValueError("Frozen candidate changed")
    dest.write_text(json.dumps(lock,indent=2)+"\n")
    out = {s:evaluate(fixed(s,obs,sectors),obs,lock) for s in ("selection","february","november")}
    for period in ("winter","january","february","march"):
        rows,truth = dense(period)
        out["dense_"+period] = evaluate(rows,truth,lock)
    (HERE/"model.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
