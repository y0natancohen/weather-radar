"""Fit a lead-dependent spatial footprint and test a two-scan temporal blend."""
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
import json
import sys

import numpy as np
from judge import compare, metrics
from models import GRID, GX, GY, counts, cv2, image_fields
from prepare import DATA, LEADS, ROOT, stamps
from round2_variants import _flow, _sample
from study import HOME, clean

OUT = ROOT / "03-multiscale"
INC = "current:2:0.35"


def compute(job):
    stamp, configs, directory = job
    cv2.setNumThreads(1)
    t = datetime.fromisoformat(stamp)
    scans = [image_fields(directory / s.strftime("%Y%m%d%H%M.png")) for s in stamps(t)]
    curr, prev = (s[0].astype(np.float32) for s in (scans[3], scans[2]))
    flow = _flow([s[0] for s in scans[1:4]])
    pad = 32
    grid = np.arange(GRID[0]-pad, GRID[-1]+pad+1, dtype=np.float32)
    x,y = np.meshgrid(grid,grid)
    scores = np.zeros((len(configs),5,3,5))
    active = [(name.split(":")[0], *[list(map(float,s.split(","))) for s in name.split(":")[1:]]) for name in configs]
    for lead in range(1,13):
        vx,vy = [_sample(v,x,y) for v in flow]
        x -= vx
        y -= vy
        if lead not in LEADS:
            continue
        i = LEADS.index(lead)
        a = _sample(curr,x,y)
        bx,by = [_sample(v,x,y) for v in flow]
        blend = .7*a + .3*_sample(prev,x-bx,y-by)
        obs = scans[4+i][0][GY,GX]
        cache = {}
        for arm,(family,sigmas,thresholds) in enumerate(active):
            sigma = sigmas[i % len(sigmas)]
            key = family,sigma
            if key not in cache:
                field = a if family == "current" else blend
                cache[key] = cv2.GaussianBlur(field,(0,0),sigma)[pad:-pad,pad:-pad]
            prob = cache[key]
            scores[arm,i] = counts(prob >= thresholds[i % len(thresholds)],prob,obs,HOME)
    return t,scores


def evaluate(name, configs, directory, dates, start):
    daily = np.zeros((len(configs),28,5,3,5))
    with ProcessPoolExecutor(max_workers=4) as pool:
        for t,scores in pool.map(compute, [(s, configs, directory) for s in dates], chunksize=4):
            daily[:,(t-start).days] += scores
    result = {c: dict(metrics=metrics(a),delta=compare(a,daily[0]),days=a.tolist()) for c,a in zip(configs,daily)}
    (OUT/(name+".json")).write_text(json.dumps(clean(result),allow_nan=False))
    return result


def fit(arms, family):
    choices = []
    for i in range(5):
        pool = [c for c in arms if c.startswith(family+":") and arms[c]["metrics"]["central"][i] >= arms[INC]["metrics"]["central"][i]]
        if not pool:
            pool = [c for c in arms if c.startswith(family+":")]
        best = max(pool,key=lambda c: arms[c]["metrics"]["weighted"][i])
        choices.append(best.split(":")[1:])
    return family+":"+":".join(",".join(row) for row in zip(*choices))


def period(stage, configs, paired):
    src = json.loads((ROOT/"02-results"/paired).read_text())
    result = evaluate(stage,configs,DATA,src["meta"]["accepted"],datetime.fromisoformat(src["spec"]["start"]))
    np.testing.assert_allclose(result[INC]["days"],src["arms"]["lk:2:0.35"]["days"],rtol=1e-6,atol=1e-5)
    return result


if __name__ == "__main__":
    grid = [f"{family}:{sigma}:{cut}" for family in ("current","blend") for sigma in (2,3,4,6,8)
            for cut in ("0.20","0.25","0.30","0.35","0.40","0.45")]
    dev = period("development",[INC,*[c for c in grid if c!=INC]],"01-footprint.json")
    choices = [fit(dev,f) for f in ("current","blend")]
    sel = period("selection",[INC,*choices],"03-selection.json")
    print({c:a["delta"] for c,a in sel.items()})
