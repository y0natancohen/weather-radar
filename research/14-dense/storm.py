"""Fit probability corrections with penalties for variable gain across two-day weather blocks.

Choose four feature families by chronological +15 validation Brier. Fit the
correction on the older period, learn shrinkage on the first half of newer
development, validate on its second half, then freeze shrinkage learned on
the whole newer period. Never use verification days for coefficients.
"""
from datetime import date
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "13-winter"))
import bounded

dep = bounded.dep
g = bounded.g
rep = bounded.rep
FAMILIES = ("signed_trend", "declines_only", "calibration_only", "trend_and_calibration")
GRID = np.linspace(0, 1, 11)


def deltas(name, p, q):
    diff = np.clip(q-p, -.05, .05)
    if name == "signed_trend":
        return np.stack((diff.clip(max=0), diff.clip(min=0)), axis=1)
    if name == "declines_only":
        return diff.clip(max=0)[:, None]
    # Limit the calibration arm to a quarter of Bernoulli variance; its sign is fitted.
    calibration = np.minimum(.05, .25*p*(1-p))
    if name == "calibration_only":
        return calibration[:, None]
    return np.stack((diff, calibration), axis=1)


def coefficients(name, p, q, rows):
    features = deltas(name, p, q)
    w = np.array([r["w"] for r in rows], dtype=float)
    y = np.array([r["y"] for r in rows])
    days = [(g.issue_time(r["scan"]) + r["horizon"]*g.MINUTE).astimezone(g.ZONE).date() for r in rows]
    block = np.array([(d-min(days)).days//2 for d in days])
    total = np.bincount(block, weights=w)
    keep = total > 0
    signed_grid = np.arange(-10, 11)/10
    if name == "calibration_only":
        params = [(x,) for x in signed_grid]
    elif name == "declines_only":
        params = [(x,) for x in GRID]
    else:
        second = signed_grid if name == "trend_and_calibration" else GRID
        params = [(x, z) for x in GRID for z in second]
    params.sort(key=lambda x: sum(v*v for v in x))
    baseline_loss = (p-y)**2
    best_score = -np.inf
    for beta in params:
        adjusted = np.clip(p + features @ beta, 1e-6, 1-1e-6)
        gain = baseline_loss - (adjusted-y)**2
        means = np.bincount(block, weights=w*gain)[keep]/total[keep]
        score = means.mean() - means.std(ddof=1)/np.sqrt(len(means))
        if score > best_score:
            best_score = score
            best = beta
    return list(best)


def predict(family, beta, p, q):
    return np.clip(p + deltas(family, p, q) @ beta, 1e-6, 1-1e-6)


def freeze(obs):
    old, new = g.load("train_old"), g.load("train")
    xold, _ = dep.matrix(old, obs, 20)
    xnew, _ = dep.matrix(new, obs, 20)
    params = dep.fit_all(xold, old, bounded.FAMILY)
    final_params = dep.fit_all(np.vstack((xold,xnew)), old+new, bounded.FAMILY)
    fitted = {name:{} for name in FAMILIES}
    scores = {}
    for h in g.LEADS:
        take = np.array([r["horizon"]==h for r in new])
        rows = [r for r in new if r["horizon"]==h]
        old_half = np.array([r["scan"][:8] < "20251208" for r in rows])
        early = [r for r,keep in zip(rows,old_half) if keep]
        late = [r for r,keep in zip(rows,old_half) if not keep]
        p = g.base(rows, "finalist")
        q = dep.forecast(xnew[take], rows, params, bounded.FAMILY)
        for name in FAMILIES:
            if h == 15:
                beta = coefficients(name,p[old_half],q[old_half],early)
                scores[name] = g.brier(late,predict(name,beta,p[~old_half],q[~old_half]))
                baseline = g.brier(late,p[~old_half])
            fitted[name][str(h)] = coefficients(name,p,q,rows)
    winner = min(scores,key=scores.__getitem__)
    lock = dict(winner=winner, scores=scores, growth=baseline, beta=fitted[winner],
                raw_params=final_params, candidates=fitted)
    path = HERE/"lock.json"
    if path.exists() and json.loads(path.read_text()) != lock:
        raise ValueError("Storm calibration lock changed")
    path.write_text(json.dumps(lock,indent=2)+"\n")
    return lock


def evaluate(rows, obs, lock, bounds=None):
    x, supported = dep.matrix(rows, obs, 20)
    h, = {r["horizon"] for r in rows}
    p = g.base(rows,"finalist")
    q = dep.forecast(x, rows, lock["raw_params"], bounded.FAMILY)
    prob = predict(lock["winner"],lock["beta"][str(h)],p,q)
    pred = dict(growth=p, live=g.base(rows,"reference"), challenger=prob)
    result = g.evaluate(rows, pred, supported, obs)
    if bounds:
        lo,hi = map(date.fromisoformat,bounds)
        blocks = np.zeros((((hi-lo).days+1)//2,4))
        for i,r in enumerate(rows):
            day = (g.issue_time(r["scan"]) + g.MINUTE*h).astimezone(g.ZONE).date()
            if not lo <= day < hi:
                raise ValueError(day)
            blocks[(day-lo).days//2] += np.array([1, *((pred[k][i]-r["y"])**2 for k in pred)]) * r["w"]
        intervals = g.gain_intervals([blocks])
        result.update(gain_vs_growth=intervals["reference"],gain_vs_live=intervals["climatology"])
    return result


def main():
    obs = g.load_minutes(HERE.parent/"07-point/cache/gauge")
    lock = freeze(obs)
    selection = g.load("selection")
    out = {"selection":{str(h):evaluate([r for r in selection if r["horizon"]==h],obs,lock) for h in g.LEADS}}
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
            raise ValueError("Frozen archive changed")
        rows = rep.previous.load_csv(archive)
        obs = g.load_minutes(cache=phase8/"cache/epoch/gauge")
        for split,bounds in manifest["periods"].items():
            selected = [r for r in rows if r["split"]==split and r["horizon"]==15]
            external[split] = evaluate(selected,obs,lock,bounds)
            counts = manifest["counts"][split]
            external[split]["planned"] = counts["sample_wet"]+counts["sample_dry"]
        out["reused_confirmation"] = external
    (HERE/"scores.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
