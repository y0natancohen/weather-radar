"""Robust week-deletion screen for separate one-hour echo and gauge heads."""
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import motion


SPEEDS=("quarter","half","three_quarters","full")
RADAR=[(r,c) for r in (0.,.1,.25) for c in (.4,.5,.6)]
GAUGE=[(mode,w,False) for mode in ("blend","adaptive","stationary") for w in (.1,.25,.5)]
GAUGE.append(("blend",.25,True))


def fractions(coverage, last_echo, repeat_weight, threshold):
    """Pixelwise degree of agreement between four speed forecasts and the initial echo."""
    votes=np.mean(coverage>=.30,axis=0)
    return (1-repeat_weight)*votes+repeat_weight*last_echo>=threshold


def split_data(split,cache):
    compare,_=motion.research_tools()
    from sites import _coast
    if cache:
        with np.load(Path(tempfile.gettempdir())/f"radar45-motion-v1-{split}.npz") as f:
            scans,radar,echo=(f[k] for k in ("scan","radar","echo"))
    else:
        scans,radar,echo=motion.acquire(split)
    lo,hi=map(compare.midnight,compare.DATES[split])
    target=scans+70
    days=(hi-lo)//1440
    day=np.clip((target-lo)//1440,0,days-1)
    echo_ok=(target[:,None]>=lo)&(target[:,None]<hi)&(echo[:,:,1]>=0)&(echo[:,:,0]>=0)
    truth=echo[:,:,1]>0
    def contingency(p):
        masks=(p&truth, p&~truth, ~p&truth)
        return np.stack([np.bincount(day,weights=(m&echo_ok).sum(1),minlength=days) for m in masks],axis=1)
    actual=echo[:,:,0]>0
    full_i=motion.SPECS.index(("full",2))
    cov=np.stack([radar[:,motion.SPECS.index((mode,2)),4:] for mode in SPEEDS])
    spatial={"repeat":contingency(actual),"full":contingency(radar[:,full_i,4:]>=.5)}
    for weight,threshold in RADAR:
        spatial[f"votes-repeat{weight:g}-threshold{threshold:g}"]=contingency(fractions(cov,actual,weight,threshold))

    start,mm=compare.gauge_array(_coast())
    y=compare.labels(mm,target-start)
    gf=compare.histories(mm,start,target,60,False)
    full=radar[:,full_i,:3]
    active=(full.max(1)>0)|(gf[:,1]>0)|(gf[:,3]>0)
    use=active&(y>=0)&(target-4>=lo)&(target+5<hi)
    obs=y[use,None]<=np.arange(4)
    def gauge_prob(mode):
        x=np.column_stack([radar[:,motion.SPECS.index((mode,2)),:3],gf])
        return compare.base_probs(x,60)[1][use]
    def losses(p):
        rps=((p.cumsum(1)[:,:4]-obs)**2).mean(1)
        return np.bincount(day[use],weights=rps,minlength=days)
    base=gauge_prob("full")
    gauge={"frozen":losses(base)}
    probs={m:gauge_prob(m) for m in ("blend","adaptive","stationary")}
    spread=np.ptp(
        np.stack([radar[:,motion.SPECS.index((m,2)),1] for m in SPEEDS]),axis=0)
    for mode,w,selective in GAUGE:
        weight=w*((spread[use,None]>=.2) if selective else 1)
        p=base+weight*(probs[mode]-base)
        gauge[f"{mode}-weight{w:g}"+("-spread" if selective else "")]=losses(p)
    support=np.bincount(day[use],minlength=days)
    return spatial,gauge,support


def csi(matrix):
    total=matrix.sum(axis=-1)
    return np.divide(matrix[...,0],total,out=np.full_like(total,np.nan,dtype=float),where=total>0)


def scores(spatial,gauge,support,sel):
    radar={k:float(csi(c[sel].sum(axis=0))) for k,c in spatial.items()}
    rain={k:float(v[sel].sum()/support[sel].sum()) for k,v in gauge.items()}
    return radar,rain


def details(spatial,gauge,support):
    radar,rain=scores(spatial,gauge,support,slice(None))
    return dict(echo={k:dict(csi=radar[k],hits=int(v[:,0].sum()),false_alarms=int(v[:,1].sum()),
                            misses=int(v[:,2].sum())) for k,v in spatial.items()},gauge_rps=rain)


def select(spatial,gauge,support):
    day=np.arange(len(support))
    views=[scores(spatial,gauge,support,slice(None))]+[
        scores(spatial,gauge,support,day//7!=i) for i in range(4)]
    radar,rain=views[0]
    spatial_keys=[k for k in radar if k not in ("repeat","full")]
    gauge_keys=[k for k in rain if k!="frozen"]
    spatial_gains={k:[r[k]-max(r["repeat"],r["full"]) for r,_ in views] for k in spatial_keys}
    gauge_gains={k:[g["frozen"]-g[k] for _,g in views] for k in gauge_keys}
    good_spatial=[k for k in spatial_keys if min(spatial_gains[k])>=.005]
    good_gauge=[k for k in gauge_keys if min(gauge_gains[k])>=.00010]
    return dict(spatial=max(good_spatial,key=radar.get) if good_spatial else "full",
                gauge=min(good_gauge,key=rain.get) if good_gauge else "frozen",
                dual=bool(good_spatial and good_gauge),spatial_screen=spatial_gains,gauge_screen=gauge_gains,
                point_spatial=max(spatial_keys,key=radar.get),point_gauge=min(gauge_keys,key=rain.get))


def compare_pair(lock,data,diagnostic=False):
    spatial,gauge,support=data
    s=lock["point_spatial" if diagnostic else "spatial"]
    g=lock["point_gauge" if diagnostic else "gauge"]
    interval_data={s:(gauge[g],spatial[s]),"reference":(gauge["frozen"],spatial["full"])}
    return dict(spatial=s,gauge=g,intervals=motion.intervals(s,"reference",interval_data,support,spatial["repeat"]))


def run(cache=False):
    path=motion.HERE/"round2-results.json"
    feb=split_data("selection",cache)
    lock=select(*feb)
    out=dict(selection=details(*feb),lock=lock)
    path.write_text(json.dumps(out,indent=1,allow_nan=False)+"\n")
    later=split_data("confirmation",cache)
    out.update(confirmation=details(*later),selected=compare_pair(lock,later),point_diagnostic=compare_pair(lock,later,True))
    path.write_text(json.dumps(out,indent=1,allow_nan=False)+"\n")


if __name__=="__main__":
    run(cache=sys.argv[1:]==["--score-cache"])
