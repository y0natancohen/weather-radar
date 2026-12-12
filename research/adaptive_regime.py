"""Compare lead-specific smoothing schedules selected using only available scans."""
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
import json

import numpy as np
from judge import compare, metrics, safe
from models import GRID, GX, GY, counts, cv2, image_fields
from prepare import DATA, LEADS, ROOT, stamps
from round2_variants import _flow, _sample
from study import HOME, clean

OUT = ROOT/"04-adaptive"
INC = "narrow"
WIDE = "wide"
SIGMAS = (2,3,4,6,8)
GATES = [f"{loss}:{n}:{mix}" for loss in ("brier","csi") for n in (1,2) for mix in ("half","full")]
COVER = [f"coverage:{threshold}" for threshold in (0.05,0.15,0.35)]


def advection(inputs, leads, margin):
    flow = _flow(inputs)
    grid = np.arange(GRID[0]-margin,GRID[-1]+margin+1,dtype=np.float32)
    x,y = np.meshgrid(grid,grid)
    curr = inputs[-1].astype(np.float32)
    for step in range(1,max(leads)+1):
        vx,vy = [_sample(v,x,y) for v in flow]
        x -= vx
        y -= vy
        if step in leads:
            yield _sample(curr,x,y)


def hinder(inputs, lead, truth):
    margin = 16
    linear = next(advection(inputs, [lead], margin))
    scores = []
    for sigma in (2,4):
        p = cv2.GaussianBlur(linear,(0,0),sigma)[margin:-margin, margin:-margin]
        pred = p>=.35
        union = np.count_nonzero(pred | truth)
        csi = np.count_nonzero(pred & truth) / union if union else 0.
        scores.append((np.square(p-truth).mean(),csi))
    return np.array([scores[0][0]-scores[1][0],scores[1][1]-scores[0][1]])


def decisions(past, configs):
    truth = past[-1][GY,GX]
    coverage = truth.mean()
    loss_arms = [name for name in configs if name.split(":")[0] in ("brier","csi")]
    h = []
    if loss_arms:
        h.append(hinder(past[:3],1,truth))
        if any(name.split(":")[1]=="2" for name in loss_arms):
            h.append(hinder(past[:2],2,truth))
    weights = []
    for name in configs:
        if name==INC:
            weights.append(0)
        elif name==WIDE:
            weights.append(2)
        elif name.startswith("coverage:"):
            weights.append(2*int(coverage>=float(name.split(":")[1])))
        else:
            loss,n,mix = name.split(":")
            improvement = np.mean(h[:int(n)],axis=0)[("brier","csi").index(loss)]
            weights.append((1 if mix=="half" else 2)*int(improvement>0 and truth.any()))
    return weights


def compute(job):
    """Return paired counts for (ISO origin, arm names, folder of archived scans)."""
    stamp,configs,directory = job
    cv2.setNumThreads(1)
    t = datetime.fromisoformat(stamp)
    images = [image_fields(directory/s.strftime("%Y%m%d%H%M.png"))[0] for s in stamps(t)]
    past = images[:4]
    weights = decisions(past,configs)
    scores = np.zeros((len(configs),5,3,5))
    pad = 32
    for i,linear in enumerate(advection(past[1:], LEADS, pad)):
        obs = images[4+i][GY,GX]
        narrow = cv2.GaussianBlur(linear,(0,0),2)[pad:-pad,pad:-pad]
        broad = cv2.GaussianBlur(linear,(0,0),SIGMAS[i])[pad:-pad,pad:-pad]
        probs = (narrow,(narrow+broad)/2,broad)
        stats = {w:counts(probs[w]>=.35,probs[w],obs,HOME) for w in set(weights)}
        scores[:,i] = [stats[w] for w in weights]
    return t,scores


def evaluate(name, configs, directory, dates, start, days=28):
    daily = np.zeros((len(configs),days,5,3,5))
    with ProcessPoolExecutor(3) as pool:
        for t,stats in pool.map(compute,[(s,configs,directory) for s in dates],chunksize=4):
            daily[:,(t-start).days] += stats
    result = {cfg:dict(metrics=metrics(a),delta=compare(a,daily[0]),days=a.tolist()) for cfg,a in zip(configs,daily)}
    (OUT/(name+".json")).write_text(json.dumps(clean(result),allow_nan=False))
    return result


def period(name, configs, paired):
    prior = json.loads((ROOT/"02-results"/paired).read_text())
    rows = evaluate(name,configs,DATA,prior["meta"]["accepted"],datetime.fromisoformat(prior["spec"]["start"]))
    np.testing.assert_allclose(rows[INC]["days"],prior["arms"]["lk:2:0.35"]["days"],rtol=1e-6,atol=1e-5)
    return rows


def main():
    dev = period("development",[INC,WIDE,*GATES,*COVER],"01-footprint.json")
    shortlist = [INC,WIDE]
    for family in ("brier","csi","coverage"):
        choices = [k for k,r in dev.items() if k.startswith(family+":") and safe(r["delta"])]
        if choices:
            shortlist.append(max(choices,key=lambda k:dev[k]["delta"]["gain15"]))
    (OUT/"shortlist.json").write_text(json.dumps(shortlist))
    val = period("selection",shortlist,"03-selection.json")
    choices = [k for k,r in val.items() if k!=INC and safe(r["delta"])]
    best = max(choices,key=lambda k:val[k]["delta"]["gain15"]) if choices else None
    score = {k:r["delta"] for k,r in val.items()}
    print(json.dumps(dict(best=best,selection=score),indent=2))


if __name__ == "__main__":
    main()
