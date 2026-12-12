"""Fit bounded-width growth forecasts, then compare the locked schedule on a frozen archive."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import date, datetime
import hashlib
import json
from pathlib import Path

import numpy as np

from judge import compare, judge, metrics, safe
from models import GRID, GX, GY, counts, cv2, image_fields
from prepare import DATA, LEADS, ROOT, stamps
from round2_variants import _flow, _sample, _recent_error

OUT = ROOT / "04-combination"
INC = "0:2:0.35"
HALO = 20


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(file, obj):
    from study import clean

    with (OUT/file).open("x") as out:
        json.dump(clean(obj), out, indent=2, allow_nan=False)


def fields(past, arms):
    masks = [m for m, _ in past]
    flow = _flow(masks[-3:])
    error = _recent_error(masks)
    curr = masks[-1].astype(np.float32)
    grid = np.arange(GRID[0]-HALO,GRID[-1]+HALO+1,dtype=np.float32)
    x,y = np.meshgrid(grid,grid)
    for lead in range(1,max(LEADS)+1):
        vx,vy = [_sample(component,x,y) for component in flow]
        x -= vx
        y -= vy
        if lead not in LEADS:
            continue
        i = LEADS.index(lead)
        linear = _sample(curr,x,y)
        correction = _sample(error,x,y)[HALO:-HALO,HALO:-HALO] * 2**(-(lead-1)/3)
        blurred = {}
        for arm in arms:
            gain, sigma, cutoff = map(float, arm.split("|")[i].split(":"))
            if sigma not in blurred:
                blurred[sigma] = cv2.GaussianBlur(linear,(0,0),sigma)[HALO:-HALO,HALO:-HALO]
            score = blurred[sigma]
            if gain:
                score = np.clip(score+gain*correction,0,1)
            yield arm,i,score,score>=cutoff


def run_origin(job):
    from study import HOME

    stamp, folder, arms = job
    cv2.setNumThreads(1)
    t = datetime.fromisoformat(stamp)
    images = [image_fields(folder/s.strftime("%Y%m%d%H%M.png")) for s in stamps(t)]
    ys = [im[0][GY,GX] for im in images[4:]]
    out = np.zeros((len(arms),5,3,5))
    for arm,i,p,decision in fields(images[:4],arms):
        out[arms.index(arm),i] = counts(decision,p,ys[i],HOME)
    return t.date(), out


def evaluate(folder,dates,first,days,arms):
    totals = np.zeros((len(arms),days,5,3,5))
    with ProcessPoolExecutor(4) as pool:
        for d,stats in pool.map(run_origin,((t,folder,arms) for t in dates),chunksize=3):
            totals[:,(d-first).days] += stats
    return {a:dict(metrics=metrics(v),days=v.tolist(),delta=compare(v,totals[0])) for a,v in zip(arms,totals)}


def stage(name,ref,arms):
    raw = json.loads((ROOT/"02-results"/ref).read_text())
    result = evaluate(DATA, raw["meta"]["accepted"], date.fromisoformat(raw["spec"]["start"]),28,arms)
    np.testing.assert_allclose(result[arms[0]]["days"],raw["arms"]["lk:2:0.35"]["days"],rtol=1e-6,atol=1e-5)
    for row in result.values():
        np.testing.assert_array_equal(np.array(row["days"])[:,:2],np.array(result[arms[0]]["days"])[:,:2])
    dump(name+".json",result)
    return result


def develop():
    base = "|".join([INC]*5)
    grid = [base]
    for gain in (.25,.5):
        for width in (2,3,4):
            for cutoff in (.30,.35,.40):
                grid.append("|".join([INC]*2+[f"{gain}:{width}:{cutoff}"]*3))
    dev = stage("development","01-footprint.json",grid)
    choices = [INC]*2
    for i in range(2,5):
        feasible = [k for k,r in dev.items() if r["metrics"]["central"][i]>=dev[base]["metrics"]["central"][i]]
        best = max(feasible,key=lambda k:dev[k]["metrics"]["weighted"][i])
        choices.append(best.split("|")[i])
    finalist = "|".join(choices)
    if finalist == base:
        raise RuntimeError("No feasible development improvement")
    dump("freeze.json",dict(finalist=finalist, source_sha=digest(Path(__file__)), development_sha=digest(OUT/"development.json")))
    validation = stage("selection","03-selection.json",[base,finalist])
    print(finalist,validation[finalist]["delta"],flush=True)


def confirm(manifest_file, folder):
    freeze = json.loads((OUT/"freeze.json").read_text())
    if digest(Path(__file__)) != freeze["source_sha"]:
        raise ValueError("Source changed since freeze")
    finalist = freeze["finalist"]
    base = "|".join([INC]*5)
    sel = json.loads((OUT/"selection.json").read_text())[finalist]["delta"]
    if not safe(sel) or sel["gain15"]<.01:
        raise ValueError("Locked model failed selection gate")
    manifest = json.loads(manifest_file.read_text())
    parse = lambda s: datetime.strptime(s,"%Y%m%d%H%M")
    dates = [parse(s).isoformat() for s in manifest["usable"]]
    all_dates = sorted(parse(s).date() for s in manifest["origins"])
    for frame in {f for stamp in manifest["usable"] for f in manifest["origins"][stamp]}:
        if digest(folder/(frame+".png")) != manifest["frames"][frame]["sha256"]:
            raise ValueError("Frame differs from archive")
    dump("blind-attempt.json",dict(manifest_sha=digest(manifest_file),finalist=finalist))
    res = evaluate(folder,dates,all_dates[0],(all_dates[-1]-all_dates[0]).days+1,[base,finalist])
    dump("confirmation.json",res)
    paired = [res[k]["days"] for k in (finalist,base)]
    wet_days = int(np.count_nonzero(np.array(paired[1])[:,2,0,2]))
    coverage = len(dates)/len(all_dates)
    verdict = judge(sel,paired,coverage>=.8 and wet_days>=4)
    verdict.update(wet_days=wet_days,coverage=coverage,finalist=finalist)
    dump("verdict.json",verdict)
    print(verdict)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest",type=Path)
    parser.add_argument("--cache",type=Path)
    args=parser.parse_args()
    if args.manifest and args.cache:
        confirm(args.manifest,args.cache)
    elif args.manifest or args.cache:
        parser.error("Supply both --manifest and --cache")
    else:
        develop()
