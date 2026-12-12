"""Choose bounded updates by chronological +15 development Brier, then freeze before selection.

Fit the base departure coefficients on the older development period. For each
candidate estimate convex shrinkage on the first half of the newer period and
compare on its second half. Refit departure on both development periods; use
all out-of-period newer predictions to lock new shrinkage. Replicate only if
+15 Brier beats growth on fixed selection. The four seasonal panels are reused.
"""
from datetime import date
from hashlib import sha256
import importlib.util
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PREV = HERE.parent / "12-departure"
spec = importlib.util.spec_from_file_location("phase12_replication", PREV / "replicate.py")
rep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rep)
dep = rep.departure
g = dep.gauge
FAMILY = "radar_and_interaction"
LIMITS = {"two_points": (.02, .02), "five_points": (.05, .05),
          "smaller_increases": (.05, .02), "convex_only": (1., 1.)}


def bounded_delta(raw, limits):
    down, up = limits
    return np.clip(raw, -down, up)


def shrink(d, y, w):
    denom = np.dot(w, d*d)
    return float(np.clip(np.dot(w*d, y) / denom, 0., 1.)) if denom else 0.


def freeze(obs):
    old, new = g.load("train_old"), g.load("train")
    old_x, _ = dep.matrix(old, obs, 20)
    new_x, _ = dep.matrix(new, obs, 20)
    old_params = dep.fit_all(old_x, old, FAMILY)
    both_params = dep.fit_all(np.vstack((old_x,new_x)), old+new, FAMILY)
    dev = {}
    for name, limits in LIMITS.items():
        coefficients = {}
        for h in g.LEADS:
            which = np.array([r["horizon"] == h for r in new])
            rows = [r for r in new if r["horizon"] == h]
            days = np.array([int(r["scan"][:8]) for r in rows])
            train = days < 20251208
            if not train.any() or train.all():
                raise ValueError("Development periods are incomplete")
            base = g.base(rows,"finalist")
            raw = dep.forecast(new_x[which], rows, old_params, FAMILY)
            d = bounded_delta(raw-base, limits)
            y = np.array([r["y"] for r in rows])
            w = np.array([r["w"] for r in rows])
            a = shrink(d[train], (y-base)[train], w[train])
            if h == 15:
                err = (base+a*d-y)**2
                score = float(np.average(err[~train],weights=w[~train]))
                baseline = float(np.average((base-y)[~train]**2,weights=w[~train]))
                heldout_a = a
            coefficients[str(h)] = shrink(d,y-base,w)
        dev[name] = dict(brier=score, growth=baseline, first_half_alpha=heldout_a,
                         alpha=coefficients)
    best = min(dev,key=lambda k: dev[k]["brier"])
    lock = dict(params=both_params, limits=LIMITS[best], alpha=dev[best]["alpha"],
                development=dev, winner=best, delay=20, age=10)
    path = HERE/"bounded-lock.json"
    saved = json.dumps(lock,indent=2)+"\n"
    if path.exists() and path.read_text() != saved:
        raise ValueError("Existing bounded lock differs")
    path.write_text(saved)
    return lock


def evaluate(rows, obs, lock, bounds=None):
    X, supported = dep.matrix(rows, obs, 20)
    p = g.base(rows, "finalist")
    q = dep.forecast(X, rows, lock["params"], FAMILY)
    alpha = np.array([lock["alpha"][str(r["horizon"])] for r in rows])
    bounded = p + alpha*bounded_delta(q-p,lock["limits"])
    pred = dict(growth=p, live=g.base(rows,"reference"), challenger=bounded, unbounded=q)
    result = g.evaluate(rows, pred, supported, obs)
    if bounds:
        lo,hi = map(date.fromisoformat,bounds)
        blocks = np.zeros((((hi-lo).days+1)//2,4))
        for i,r in enumerate(rows):
            day = (g.issue_time(r["scan"]) + g.MINUTE*r["horizon"]).astimezone(g.ZONE).date()
            if not lo <= day < hi:
                raise ValueError(day)
            losses = [(pred[k][i]-r["y"])**2 for k in ("growth","live","challenger")]
            blocks[(day-lo).days//2] += np.array([1, *losses])*r["w"]
        intervals = g.gain_intervals([blocks])
        result.update(gain_vs_growth=intervals["reference"],gain_vs_live=intervals["climatology"])
    return result


def main():
    obs = g.load_minutes(HERE.parent/"07-point/cache/gauge")
    lock = freeze(obs)
    selection = g.load("selection")
    out = {"selection":{str(h):evaluate([r for r in selection if r["horizon"]==h],obs,lock)
                        for h in g.LEADS}}
    if out["selection"]["15"]["gain_vs_growth"]["brier_gain"] > 0:
        external = {}
        for split in ("february","november"):
            rows, planned = rep.phase_seven(split,obs)
            external[split] = evaluate(rows,obs,lock,rep.previous.DATES[split])
            external[split]["planned"] = planned
        phase8 = rep.previous.FUSION
        archive = phase8/"new-epoch.csv.gz"
        manifest = json.loads((phase8/"new-epoch-summary.json").read_text())
        if sha256(archive.read_bytes()).hexdigest() != manifest["csv_sha256"]:
            raise ValueError("Frozen archive has changed")
        rows = rep.previous.load_csv(archive)
        obs = g.load_minutes(cache=phase8/"cache/epoch/gauge")
        for split,bounds in manifest["periods"].items():
            selected = [r for r in rows if r["split"]==split and r["horizon"]==15]
            external[split] = evaluate(selected,obs,lock,bounds)
            counts = manifest["counts"][split]
            external[split]["planned"] = counts["sample_wet"]+counts["sample_dry"]
        out["reused_confirmation"] = external
    (HERE/"bounded-results.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
