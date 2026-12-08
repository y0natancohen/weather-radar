"""Measure how a one-minute change in verification time changes paired radar scores."""
import csv
import gzip
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "23-persistence"))
from gauge_backup import PERIODS, g, station_archive


def evaluate(period):
    start, end, archive, _ = PERIODS[period]
    obs = station_archive(archive)
    rows, outcomes, days = [], [], []
    eligible = 0
    with gzip.open(HERE.parent / "21-long" / f"{period}-raw.csv.gz", "rt") as stream:
        for r in csv.DictReader(stream):
            if r["horizon"] != "30" or r.get("supported", "1") != "1":
                continue
            target = g.issue_time(r["scan"]) + 15 * g.MINUTE
            day = target.astimezone(g.ZONE).date()
            if not start <= day.isoformat() < end:
                continue
            eligible += 1
            times = [target + offset * g.MINUTE for offset in (-1, 0, 1)]
            if any(t not in obs for t in times):
                continue
            rows.append(dict(scan=r["scan"], horizon=15, growth=float(r["growth25"]), live=float(r["live25"])))
            outcomes.append([int(obs[t] > 0) for t in times])
            days.append(day.toordinal())
    if len({r["scan"] for r in rows}) != len(rows):
        raise ValueError("Repeated scan within a calendar")
    return rows, outcomes, days, eligible


def report(parts):
    rows, y, days = [sum((part[i] for part in parts), []) for i in range(3)]
    y, days = np.asarray(y), np.array(days)
    growth, live = (g.base(rows, model)[:, None] for model in ("finalist", "reference"))
    result = {}
    for j, offset in enumerate((-1, 0, 1)):
        target = y[:, j:j+1]
        a, b = ((q - target).ravel()**2 for q in (growth, live))
        block = (days - days.min()) // 2
        _, idx = np.unique(block, return_inverse=True)
        a_sum, b_sum = (np.bincount(idx, weights=loss) for loss in (a,b))
        picks = np.random.default_rng(25).integers(len(a_sum), size=(5000, len(a_sum)))
        gains = 1 - a_sum[picks].sum(axis=1) / b_sum[picks].sum(axis=1)
        result[offset] = dict(wet=int(target.sum()), growth_brier=float(a.mean()), live_brier=float(b.mean()),
                              growth_skill=float(1-a.mean()/b.mean()), interval=np.quantile(gains,[.025,.975]).tolist(),
                              exact_wet_now_dry=int(((y[:,1]==1)&(target[:,0]==0)).sum()),
                              exact_dry_now_wet=int(((y[:,1]==0)&(target[:,0]==1)).sum()))
    return dict(n=len(rows), supported=sum(p[3] for p in parts), wet_dates=len(set(days[y[:,1]==1])),
                isolated=int(((y[:,0]==0)&(y[:,1]==1)&(y[:,2]==0)).sum()), offsets=result)


if __name__ == "__main__":
    panels = {p:evaluate(p) for p in PERIODS}
    result = {p:report([data]) for p,data in panels.items()}
    result["winter_2026"] = report([panels[p] for p in ("january","february","march")])
    (HERE/"minute-sensitivity.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
