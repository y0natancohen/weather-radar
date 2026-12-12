"""Score the frozen combined model at the scan leads used for advance warnings."""
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from combined_growth import HALO, OUT, digest
from models import GRID, GX, GY, counts, cv2, image_fields
from prepare import ROOT
from round2_variants import _flow, _recent_error, _sample
from study import HOME, clean

ARCHIVE = ROOT / "04-coverage/fallback"


def forecasts(past, steps, params):
    masks = [frame[0] for frame in past]
    flow = _flow(masks[-3:])
    residual = _recent_error(masks)
    current = masks[-1].astype(np.float32)
    grid = np.arange(GRID[0]-HALO, GRID[-1]+HALO+1, dtype=np.float32)
    x, y = np.meshgrid(grid, grid)
    for step in range(1, max(steps)+1):
        vx, vy = [_sample(v,x,y) for v in flow]
        x -= vx
        y -= vy
        if step not in steps:
            continue
        gain, sigma, cutoff = [np.interp(step, [1,2,3,6,12], series) for series in params.T]
        advected = _sample(current,x,y)
        base = cv2.GaussianBlur(advected,(0,0),2)[HALO:-HALO,HALO:-HALO]
        smooth = cv2.GaussianBlur(advected,(0,0),sigma)[HALO:-HALO,HALO:-HALO]
        correction = _sample(residual,x,y)[HALO:-HALO,HALO:-HALO]
        corrected = np.clip(smooth + gain*correction*2**(-(step-1)/3),0,1)
        yield step, [(base,base>=.35), (corrected,corrected>=cutoff)]


def case(job):
    past_keys, targets, params = job
    cv2.setNumThreads(1)
    def load(key):
        return image_fields(ARCHIVE / "cache" / (key+".png"))
    past = [load(k) for k in past_keys]
    result = []
    for step, models in forecasts(past, targets, params):
        obs = load(targets[step])[0][GY,GX]
        result.append((step, [counts(pred,p,obs,HOME) for p,pred in models]))
    return result


def main():
    main_data = json.loads((ARCHIVE/"manifest.json").read_text())
    supplement = json.loads((ARCHIVE/"supplemental-manifest.json").read_text())
    freeze = json.loads((OUT/"freeze.json").read_text())
    params = np.array([s.split(":") for s in freeze["finalist"].split("|")],dtype=float)
    jobs = []
    complete = []
    matched = set(main_data["usable"]) & set(supplement["usable"])
    for key, frames in main_data["origins"].items():
        inputs = frames[:4]
        if any(main_data["frames"][s]["status"]!="ok" for s in inputs):
            continue
        targets = {step:s for step,s in zip((4,5),supplement["origins"][key]) if supplement["frames"][s]["status"]=="ok"}
        if targets:
            for names, manifest in ((inputs,main_data),(targets.values(),supplement)):
                for s in names:
                    if digest(ARCHIVE/"cache"/(s+".png")) != manifest["frames"][s]["sha256"]:
                        raise ValueError("Archive hash mismatch for "+s)
            jobs.append((inputs,targets,params))
            complete.append(key in matched)
    sums = {(k, scope):np.zeros((2,3,5)) for k in (4,5) for scope in ("available", "common")}
    cases = dict.fromkeys(sums,0)
    with ProcessPoolExecutor(4) as pool:
        for is_complete,result in zip(complete,pool.map(case,jobs,chunksize=4)):
            for step, rows in result:
                for scope in (("available","common") if is_complete else ("available",)):
                    sums[step,scope] += rows
                    cases[step,scope] += 1
    answer = {}
    for (step,scope), a in sums.items():
        csi = np.divide(a[:,:,0],a[:,:,1],out=np.full((2,3),np.nan),where=a[:,:,1]>0)
        weighted = .6*csi[:,0] + .4*csi[:,1]
        answer[f"{5*step}_{scope}"] = dict(cases=cases[step,scope],weighted=weighted.tolist(),central=csi[:,0].tolist(),
                               home=csi[:,2].tolist(),counts=a.tolist())
    (OUT/"warning-time.json").write_text(json.dumps(clean(answer),indent=2,allow_nan=False))
    print({k:v["weighted"] for k,v in answer.items()})


if __name__ == "__main__":
    main()
