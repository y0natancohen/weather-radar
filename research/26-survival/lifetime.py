"""Fit coastal arrival probabilities using the tracked lifetime of offshore echoes."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"25-onset"))
import phase_error as phase

g = phase.g
extract = phase.extract
ARMS = {"persistence":(0,1), "decay":(2,), "both":(0,1,2)}


def survival(paths):
    fields = [extract.read(p)[0] for p in paths]
    y,x = phase.Y,phase.X
    area = np.s_[y-50:y+51,x-50:x+51]
    dx,dy = phase.velocity(fields[-2][area],fields[-1][area])
    if dx <= 0:
        return [0.,0.,0.]
    patches = []
    for i,field in enumerate(fields):
        lead = 8-i
        xx,yy = x-dx*lead,y-dy*lead
        patch = field[yy-4:yy+5,xx-4:xx+5]
        if patch.shape != (9,9):
            raise ValueError("Radar footprint clipped")
        patches.append(patch>0)
    latest = patches[-1]
    older = np.sum(patches[:-1],axis=0)
    return [float((latest & (older>=2)).mean()),float((latest & (older==0)).mean()),
            float(((~latest) & (older>=2)).mean())]


def attach(rows,files,cache):
    if cache.exists():
        vals=json.loads(cache.read_bytes())
        if set(vals)!={r["scan"] for r in rows}:
            raise ValueError("Cached scan list differs")
    else:
        jobs=[[files[t] for t in extract.input_stamps(r["scan"])] for r in rows]
        with ThreadPoolExecutor(max_workers=4) as pool:
            vals=dict(zip((r["scan"] for r in rows),pool.map(survival,jobs),strict=True))
        cache.write_text(json.dumps(vals)+"\n")
    for r in rows:
        r["survival"]=vals[r["scan"]]
    return rows


def data(rows,arm):
    return np.array([r["survival"] for r in rows])[:,ARMS[arm]]


def fit(rows,arm,physical=False):
    x=data(rows,arm); w=np.array([r["w"] for r in rows],float);w/=w.sum()
    y=np.array([r["y"] for r in rows]);base=logit(g.base(rows,"finalist"))
    def fun(beta):
        p=expit(base+x@beta)
        return w@(p-y)**2+.0002*beta@beta,x.T@(2*w*(p-y)*p*(1-p))+.0004*beta
    bounds=[(0.,3.),(0.,3.),(-3.,0.)] if physical else [(-3.,3.)]*x.shape[1]
    opt=minimize(fun,np.zeros(x.shape[1]),jac=True,bounds=bounds,method="L-BFGS-B",options=dict(ftol=1e-15,gtol=1e-9))
    if not opt.success:
        raise ValueError(opt.message)
    return opt.x.tolist()


def predict(rows,arm,coef):
    p=g.base(rows,"finalist")
    delta=data(rows,arm)@coef
    return np.where(delta==0,p,expit(logit(p)+delta))


def score(rows,obs,lock):
    growth=g.base(rows,"finalist")
    phase_p=phase.predict(rows,lock["phase"]["winner"],lock["phase"]["weight"])
    q=predict(rows,lock["arm"],lock["coef"])
    live=g.base(rows,"reference")
    supported=np.ones(len(rows),bool)
    scores=g.evaluate(rows,dict(growth=growth,live=live,challenger=q,phase=phase_p),supported,obs)
    scores["vs_phase"]=g.evaluate(rows,dict(growth=phase_p,live=live,challenger=q),supported,obs)["gain_vs_growth"]
    delta=q-growth
    for name,mask in (("raised",delta>.001),("lowered",delta<-.001),("phase_changes",abs(phase_p-growth)>.001)):
        y=np.array([r["y"] for r in rows]);scores[name]=dict(n=int(mask.sum()),wet=int(y[mask].sum()))
    for c in scores["cases"].values():
        record=next(r for r in rows if r["scan"]==c["scan"])
        c["tracked_fraction"]=record["survival"]
    if "physical" in lock:
        scores["physical_diagnostic"]=score(rows,obs,dict(arm="both",coef=lock["physical"]["coef"],phase=lock["phase"]))
    return scores


def main():
    phase.cv2.setNumThreads(1)
    files=extract.index_images((*extract.RADAR_FOLDERS,*extract.ENRICHED,phase.POINT/"cache/radar",phase.POINT/"cache/replication/radar",
                                phase.POINT/"cache/calendar",*sorted(phase.R.glob("*/cache/radar")),
                                phase.R/"20-revisions/work/feb-cache",phase.R/"20-revisions/work/supplement"))
    obs=g.load_minutes(phase.POINT/"cache/gauge")
    def panel(name):
        return attach(phase.panel(name,files,obs),files,HERE/f"features-{name}.json")
    old,recent=panel("train_old"),panel("train")
    dev={arm:g.brier(recent,predict(recent,arm,fit(old,arm))) for arm in ARMS}
    arm=min(dev,key=dev.__getitem__)
    lock=dict(arm=arm,coef=fit(old+recent,arm),dev=dev,baseline=g.brier(recent,g.base(recent,"finalist")),
              phase=json.loads((phase.HERE/"phase-lock.json").read_bytes()))
    path=HERE/"lifetime-lock.json"
    physical=dict(coef=fit(old+recent,"both",True),dev=g.brier(recent,predict(recent,"both",fit(old,"both",True))))
    if path.exists():
        previous=json.loads(path.read_bytes())
        if previous.pop("physical",physical)!=physical or previous!=lock:
            raise ValueError("Frozen coefficients changed")
    lock["physical"]=physical
    path.write_text(json.dumps(lock,indent=2)+"\n")
    out={}
    def save():
        (HERE/"lifetime-scores.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    for name in ("selection","november","february"):
        out[name]=score(panel(name),obs,lock);save()
    for name in ("march","january","february","winter"):
        rows,truth,_=phase.dense(name,files)
        attach(rows,files,HERE/f"features-dense-{name}.json")
        out["dense_"+name]=score(rows,truth,lock);save()


if __name__=="__main__":
    main()
