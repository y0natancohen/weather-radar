"""Test same-budget dry-minute sampling on fully scored historical +15 radar forecasts."""
import csv
from datetime import datetime
import gzip
import json
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
R=HERE.parent
sys.path.insert(0,str(R/"16-forward"))
import mixture as m

def load():
    obs=m.G.load_minutes(cache=R/"13-winter/cache/gauge")
    rows=m.winter_rows(15,obs)
    p,_,q,_,_=m.prediction_inputs(rows,obs,json.loads((R/"14-dense/lock.json").read_bytes()))
    winter=[(m.G.issue_time(r["scan"])+15*m.G.MINUTE,r["y"],pi,qi) for r,pi,qi in zip(rows,p,q,strict=True)]
    yield "winter",winter,obs
    obs=m.G.load_minutes(cache=R/"16-forward/cache/gauge",extra_dir=R/"07-point/cache/gauge")
    with gzip.open(R/"16-forward/predictions.csv.gz","rt") as f:
        groups={"january":[],"march":[]}
        for r in csv.DictReader(f):
            if r["supported"]=="1" and r["eligible15"]=="1" and r["y15"]!="":
                groups[r["period"]].append((datetime.fromisoformat(r["target15"]),int(r["y15"]),float(r["p_growth15"]),float(r["p_challenger15"])))
    with gzip.open(R/"20-revisions/work/feb-cache/predictions.csv.gz","rt") as f:
        groups["february"]=[(datetime.fromisoformat(r["target"]),int(r["wet"]),float(r["growth"]),float(r["challenger"])) for r in csv.DictReader(f) if r["supported"]=="1"]
    for name,rows in groups.items():yield name,rows,obs

def estimate(rows,obs,balanced,ratio=None,budget_multiplier=1):
    rng=np.random.default_rng(3026)
    if len({r[0] for r in rows})!=len(rows):raise ValueError("Duplicate target")
    if any(int(obs[t]>0)!=y for t,y,_,_ in rows):raise ValueError("Target mismatch")
    day=np.array([t.astimezone(m.G.ZONE).date().toordinal() for t,*_ in rows])
    wet,base,model=np.array([r[1:] for r in rows]).T
    loss=(wet-base)**2-(wet-model)**2
    stamps=np.array([int(r[0].timestamp()/60) for r in rows])
    rainy=np.array(sorted(int(t.timestamp()/60) for t,mm in obs.items() if mm>0))
    hits=np.searchsorted(rainy,stamps+60)>np.searchsorted(rainy,stamps-60)
    width=2000
    draws=np.full(width,loss[wet==1].sum());total_var=0.;budget=0
    for d in sorted(set(day)):
        ids=np.flatnonzero((day==d)&(wet==0))
        if not len(ids):continue
        n=min(len(ids),budget_multiplier*int(np.ceil(len(ids)/30)));budget+=n
        near=ids[hits[ids]];far=ids[~hits[ids]]
        if balanced and len(near) and len(far) and n>=2:
            target=(n+1)//2 if ratio is None else int(round(n*len(near)*ratio/(len(near)*ratio+len(far))))
            a=min(n-1,len(near),max(1,n-len(far),target))
            groups=((near,a),(far,n-a))
        else:groups=((ids,n),)
        for pop,size in groups:
            if not 0<size<=len(pop):raise ValueError("Invalid stratum size")
            val=loss[pop];N=len(pop)
            if N==size:
                draws+=val.sum();continue
            total_var+=N*N*(1-size/N)*val.var(ddof=1)/size
            choices=np.argpartition(rng.random((width,N)),size-1,axis=1)[:,:size]
            draws+=val[choices].sum(axis=1)*N/size
    draws/=len(rows)
    truth=loss.mean()
    return dict(n=len(rows),wet=int(wet.sum()),dry_sample=budget,near_dry=int(((wet==0)&hits).sum()),
                near_dry_sd=float(loss[(wet==0)&hits].std()),far_dry_sd=float(loss[(wet==0)&~hits].std()),
                reference_brier=float(np.mean((wet-base)**2)),challenger_brier=float(np.mean((wet-model)**2)),
                exact_gain=float(truth),design_standard_error=float(np.sqrt(total_var)/len(rows)),
                reversed_fraction=float(np.mean(draws*truth<0)),bias=float(draws.mean()-truth),
                sampled_gain_range=np.quantile(draws,[.025,.975]).tolist(),draws=width)

def main():
    out={}
    for name,rows,obs in load():
        a=estimate(rows,obs,False);b=estimate(rows,obs,True)
        if name=="winter":
            ratio=a["near_dry_sd"]/a["far_dry_sd"]
            raw=json.dumps(dict(training="winter 2025",near_to_far_sd=ratio),indent=2)+"\n"
            dest=HERE/"allocation-lock.json"
            if dest.exists() and dest.read_text()!=raw:raise ValueError("Frozen sampling allocation differs")
            dest.write_text(raw)
        c=estimate(rows,obs,True,ratio)
        out[name]=dict(uniform=a,near_showers=b,trained_allocation=c,uniform_double=estimate(rows,obs,False,budget_multiplier=2))
        print(name,a["n"],a["dry_sample"],a["reversed_fraction"],b["reversed_fraction"],b["design_standard_error"]/a["design_standard_error"])
    (HERE/"sampling.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
if __name__=="__main__":main()
