"""Train ten centered-label challengers and replay chronologically locked choices."""
import json
from pathlib import Path
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent/"40-horizons"), str(HERE.parents[1]/"serving")]
import dataset
from calibration import horizon_models

ZONE = ZoneInfo("Asia/Jerusalem")
LEVELS = np.arange(4)
NAMES = ("baseline", "growth", "nonlinear", "radar", "gauge", "combined", "interaction",
         "pooled", "active_fit", "baseline_blend", "specialist_blend")


def labels(mm, indices):
    positions = indices[:, None] + np.arange(-2, 3)
    window = np.where((positions>=0)&(positions<len(mm)), mm[positions.clip(0,len(mm)-1)], np.nan)
    valid = np.isfinite(window).all(axis=1)
    ticks = np.rint(window.sum(axis=1)*10)
    return np.where(valid, np.digitize(ticks, [1, 2, 3, 7]), -1)


def features(x, h, name):
    growth, live, nearby, recent, hour, age, missing = x.T
    gauge = np.column_stack([np.log1p(recent), np.log1p(hour), age, missing])
    if name == "growth":
        return x[:, :1]
    if name == "nonlinear":
        return np.column_stack([growth, growth**2, np.sqrt(growth)])
    if name == "radar":
        return x[:, :3]
    if name == "gauge":
        return gauge
    common = np.column_stack([x[:, :3], gauge])
    if name == "pooled":
        return np.column_stack([common, np.full(len(x), h == 30), np.full(len(x), h == 60)])
    if name == "interaction":
        return np.column_stack([common, growth*np.log1p(recent), nearby*np.log1p(hour), growth*live])
    return common


def fit(x, y, *, maxiter=600):
    mu, sd = x.mean(0), x.std(0)
    sd[sd < 1e-8] = 1
    a = np.column_stack([np.ones(len(x)), (x-mu)/sd])
    observed = y[:, None] <= LEVELS

    def objective(flat):
        b = flat.reshape(a.shape[1], 5)
        p = softmax(a @ b, axis=1)
        err = p.cumsum(1)[:, :4] - observed
        dp = np.column_stack([np.cumsum(err[:, ::-1], axis=1)[:, ::-1], np.zeros(len(x))]) / 2
        grad = a.T @ (p*(dp-(p*dp).sum(1, keepdims=True))) / len(x)
        grad[1:] += .002*b[1:]
        return np.mean(err**2) + .001*np.sum(b[1:]**2), grad.ravel()

    result = minimize(objective, np.zeros(a.shape[1]*5), jac=True, method="L-BFGS-B",
                      options={"maxiter":maxiter, "ftol":1e-12,"gtol":1e-8})
    if not result.success:
        raise RuntimeError(result.message)
    return mu, sd, result.x.reshape(a.shape[1],5)


def data(labeler, offsets):
    splits = dataset.load()
    mm, start, storms = dataset.study.gauge_inputs()
    bounds = {"selection":("2026-02-01","2026-03-01"),"confirmation":("2026-11-23","2026-12-07")}
    out, used = {}, set()
    for split, rows in splits.items():
        out[split] = {}
        ids = set()
        for h,(t,y,_,_,x) in rows.items():
            if split in bounds:
                lo,hi = map(dataset.study.prior.midnight,bounds[split])
                keep=(t>=lo)&(t<hi)
                t,y,x=t[keep],y[keep],x[keep]
            lo,hi = map(dataset.study.prior.midnight, bounds[split] if split in bounds else dataset.study.SPLITS[split])
            inside = (t+offsets[0]>=lo)&(t+offsets[-1]<hi)
            # The original five-minute experiment used calendar membership by target time.
            if offsets[0] != -2 or offsets[-1] != 2:
                t,y,x=t[inside],y[inside],x[inside]
            idx=t-start
            target=labeler(mm,idx)
            known=target>=0
            idx,t,y,x,target=idx[known],t[known],y[known],x[known],target[known]
            ids.update(storms[int(epoch)] for epoch in (t[target>0,None]+offsets).ravel() if epoch in storms)
            dates=np.array([datetime.fromtimestamp(int(v)*60,ZONE).date().isoformat() for v in t])
            out[split][h]=dict(t=t,x=x,y=target,exact=y,prev=labeler(mm,idx-5),day=dates,
                               active=(x[:,:3].max(1)>0)|(x[:,4]>0)|(x[:,6]>0))
        assert not ids & used
        used.update(ids)
        print(split,"storms",len(ids),flush=True)
    return out


def train(rows):
    fits = {}
    xx,yy=[],[]
    for h,d in rows.items():
        for name in NAMES[1:9]:
            a=features(d["x"],h,name)
            if name=="pooled":
                xx.append(a)
                yy.append(d["y"])
            else:
                mask=d["active"] if name=="active_fit" else slice(None)
                fits[h,name]=fit(a[mask],d["y"][mask])
    fits["pooled"]=fit(np.concatenate(xx),np.concatenate(yy))
    return fits


def predictions(h,x,fits):
    coeff,shares=horizon_models()[h]
    wet=dataset.study.prior.growth_probability(x[:,0],coeff)
    out={"baseline":np.column_stack([1-wet,wet[:,None]*shares])}
    for name in NAMES[1:9]:
        mu,sd,b=fits["pooled" if name=="pooled" else (h,name)]
        out[name]=softmax((features(x,h,name)-mu)/sd @ b[1:]+b[0],axis=1)
    out["baseline_blend"]=(out["baseline"]+out["combined"])/2
    out["specialist_blend"]=(out["nonlinear"]+out["interaction"])/2
    return out


def score(p,d):
    assert np.all(p>=0) and np.allclose(p.sum(1),1)
    active=d["active"]
    a=p[active]
    y=d["y"][active]
    prev=d["prev"][active]
    wet=y>0
    risk=1-a[:,0]
    err=((a.cumsum(1)[:,:4]-(y[:,None]<=LEVELS))**2).mean(1)
    full=((p.cumsum(1)[:,:4]-(d["y"][:,None]<=LEVELS))**2).mean(1)
    def mean(v):
        return float(np.mean(v)) if len(v) else None
    bins=[]
    for lo,hi in [(0,.1),(.1,.3),(.3,.6),(.6,.8),(.8,1.00001)]:
        sel=(risk>=lo)&(risk<hi)
        bins.append([int(sel.sum()),mean(risk[sel]),mean(wet[sel])])
    return dict(active_n=len(y),total=len(p),active_rps=mean(err),calendar_rps=mean(full),
                exact=mean(((a.cumsum(1)[:,:4]-(d["exact"][active,None]<=LEVELS))**2)),
                brier=mean((risk-wet)**2),pred=mean(risk),obs=mean(wet),bins=bins,
                onset=mean(err[wet&(prev==0)]),stop=mean(err[(~wet)&(prev>0)]),
                onset_n=int((wet&(prev==0)).sum()),stop_n=int(((~wet)&(prev>0)).sum()),
                days={str(k):[int((d["day"][active]==k).sum()),float(err[d["day"][active]==k].sum())]
                      for k in np.unique(d["day"][active])})


def main(labeler=labels, offsets=np.arange(-2,3), output=HERE):
    panels=data(labeler, offsets)
    fits=train(panels["train"])
    results={}
    for split in ("selection","confirmation"):
        out={}
        for h,d in panels[split].items():
            out[h]={}
            for name,p in predictions(h,d["x"],fits).items():
                out[h][name]=score(p,d)
                if split=="confirmation" and name in ("baseline",winner):
                    clock=int(datetime(2026,12,6,13,tzinfo=ZONE).timestamp()//60)
                    at=np.flatnonzero(d["t"]==clock)
                    if len(at)!=1:
                        raise ValueError("Missing December 6 case")
                    out[h][name]["case_1300"]=p[at[0]].tolist()
        results[split]=out
        if split=="selection":
            winner=min(NAMES[1:],key=lambda n:np.mean([r[n]["active_rps"] for r in out.values()]))
            print("selection lock",winner,flush=True)
            (output/"selection.json").write_text(json.dumps({"winner":winner,"parameters":{str(key):[v.tolist() for v in params] for key,params in fits.items()},"selection":out},indent=1)+"\n")
    rows=results["confirmation"]
    dates=sorted(set.intersection(*(set(r[winner]["days"]) for r in rows.values())))
    draws=np.random.default_rng(42).integers(len(dates),size=(5000,len(dates)))
    deltas=[]
    for r in rows.values():
        cases=np.array([r[winner]["days"][k][0] for k in dates])
        diff=np.array([r[winner]["days"][k][1]-r["baseline"]["days"][k][1] for k in dates])
        deltas.append(diff[draws].sum(1)/cases[draws].sum(1))
    results["delta95"]=np.quantile(np.mean(deltas,axis=0),[.025,.975]).tolist()
    (output/"results.json").write_text(json.dumps(results,indent=1,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
