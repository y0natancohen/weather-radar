"""One-hour radar motion and gauge RPS study, with scan-only projection helpers."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import importlib.util
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
from scipy.special import softmax

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/"05-sequence"),str(HERE.parent),str(HERE.parents[1])]
import cv2
from features import GRID, HALO, LEADS as FROZEN_STEPS, PARAM
from round2_variants import _flow, _recent_error, _sample

LEAD=60
STEPS=14
SPEEDS=("stationary","quarter","half","three_quarters","full")
ROUTES=(*SPEEDS,"blend","adaptive")
SPECS=tuple((mode,blur) for mode in ROUTES for blur in ((2,1,4) if mode in ("half","full") else (2,)))
LATTICE={f"grid_{i}_{j}":(32.08+2*j/111.195,34.78+2*i/(111.195*np.cos(np.radians(32.08))))
         for i in (-1,0,1) for j in (-1,0,1)}
COAST=(32.0580,34.7588)
SITES={"coast":COAST,**LATTICE}
@lru_cache(maxsize=1)
def research_tools():
    # The live service also loads a module named compare, with a different schema.
    prior=HERE.parent/"44-spatial"
    sys.path.insert(0,str(prior))
    spec=importlib.util.spec_from_file_location("spatial_compare44",prior/"compare.py")
    compare=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(compare)
    return compare, compare.fields


def grids(frames,specs=SPECS):
    """Yield growth, smoothed coverage and projected echo strength from four input scans.

    Each speed is a fraction of distance along one fixed, backward-integrated
    flow path. All dimensions and speed fractions are in radar pixels/scan.
    """
    masks=[v[0] for v in frames]
    if len(masks)!=4:
        raise ValueError("Expected four consecutive scans")
    if not any(np.any(mask) for mask in masks):
        zero=np.zeros((len(GRID),len(GRID)),np.float32)
        for spec in specs:
            yield spec,(zero,zero,zero)
        return
    coords=np.arange(GRID[0]-HALO,GRID[-1]+HALO+1,dtype=np.float32)
    x,y=np.meshgrid(coords,coords)
    residual=_recent_error(masks)
    reliability=np.clip(1-2*np.abs(_sample(residual,x,y)),0,1)[HALO:-HALO,HALO:-HALO]
    flow=_flow(masks[-3:])
    demand={mode for mode,_ in specs}
    if "blend" in demand:
        demand.update(("half","three_quarters","full"))
    if "adaptive" in demand:
        demand.update(("half","full"))
    positions={}
    wanted={STEPS*i/4:mode for i,mode in enumerate(SPEEDS) if mode in demand}
    # Motion uses the same update at full speed as the incumbent optical flow.
    for step in range(STEPS+1):
        if step in wanted:
            positions[wanted[step]]=(x.copy(),y.copy())
        if step==STEPS:
            break
        dx,dy=[_sample(v,x,y) for v in flow]
        if step+.5 in wanted:
            positions[wanted[step+.5]]=(x-.5*dx,y-.5*dy)
        x-=dx
        y-=dy
    gain,width,_=[np.interp(STEPS,FROZEN_STEPS,series) for series in PARAM.T]
    def blur(a,sigma):
        return cv2.GaussianBlur(a,(0,0),sigma)[HALO:-HALO,HALO:-HALO]

    @lru_cache(maxsize=None)
    def single(mode,sigma):
        x,y=positions[mode]
        echo=_sample(masks[-1].astype(np.float32),x,y)
        error=_sample(residual,x,y)[HALO:-HALO,HALO:-HALO]*2**(-(STEPS-1)/3)
        growth=np.clip(blur(echo,width)+gain*error,0,1)
        return growth,blur(echo,sigma),blur(_sample(frames[-1][1],x,y),2)

    for mode,sigma in specs:
        if mode=="blend":
            result=tuple((a+b+c)/3 for a,b,c in zip(single("half",sigma),single("three_quarters",sigma),single("full",sigma),strict=True))
        elif mode=="adaptive":
            result=tuple((1-reliability)*a+reliability*b for a,b in zip(single("half",sigma),single("full",sigma),strict=True))
        else:
            result=single(mode,sigma)
        yield (mode,sigma),result


def project60(frames,mode,blur):
    """Pure scan-to-grid projection for one selected configuration."""
    if (mode,blur) not in SPECS:
        raise ValueError("Unknown one-hour motion configuration")
    return next(grids(frames,[(mode,blur)]))[1]


def project_job(job):
    _,fields=research_tools()
    epoch,paths,points=job
    frames=[fields.frame_at(p,fields.radar.p.CENTER) for p in paths]
    if any(v is None for v in frames):
        return epoch,None
    outputs=[]
    for _,(growth,coverage,rank) in grids(frames):
        x,y=points[0]
        gauge=[growth[y,x],coverage[y,x],growth[y-2:y+3,x-2:x+3].max(),rank[y,x]]
        echoes=[coverage[gy,gx] for gx,gy in points[1:]]
        outputs.append([*gauge,*echoes])
    return epoch,np.asarray(outputs,dtype=np.float32)


def acquire(split):
    compare,fields=research_tools()
    a,b=compare.DATES[split]
    lo,hi=map(compare.midnight,(a,b))
    scans=range(lo-70,hi-10,15)
    points=tuple(fields.coordinates(SITES)[fields.radar.p.CENTER].values())
    files=fields.archive()
    jobs=[]
    for s in scans:
        names=[fields.stamp(s-d) for d in (15,10,5,0)]
        if all(n in files for n in names):
            jobs.append((s,tuple(files[n] for n in names),points))
    dates=[]; arrays=[]
    with ProcessPoolExecutor(6,initializer=fields.radar.single_thread) as pool:
        for s,values in pool.map(project_job,jobs,chunksize=16):
            if values is not None:
                dates.append(s)
                arrays.append(values)
    targets=fields.echoes(LATTICE,{t for s in dates for t in (s,s+70)})
    echo=np.array([[[obs.get(s,-1),obs.get(s+70,-1)] for obs in targets.values()] for s in dates])
    return np.asarray(dates),np.asarray(arrays),echo


def acquire_local_cache():
    # Scratch files contain derived public radar values. Never use as a shared model artifact.
    compare,_=research_tools()
    for split in compare.DATES:
        data=acquire(split)
        target=Path(tempfile.gettempdir())/("radar45-motion-v1-"+split+".npz")
        np.savez_compressed(target,scan=data[0],radar=data[1],echo=data[2])
        print(split,data[0].shape,flush=True)


def score_split(split,scan,radar,echo):
    compare,_=research_tools()
    from sites import _coast
    strength_fit=np.asarray(json.loads((HERE.parent/"44-spatial/lock.json").read_text())["fits"]["60"]["strength"])
    lo,hi=map(compare.midnight,compare.DATES[split])
    t=scan+70
    ndays=(hi-lo)//1440
    day=np.clip((t-lo)//1440,0,ndays-1)
    start,mm=compare.gauge_array(_coast())
    idx=t-start
    y=compare.labels(mm,idx)
    history=compare.histories(mm,start,t,60,False)
    i_full=SPECS.index(("full",2))
    active=(radar[:,i_full,:3].max(1)>0)|(history[:,1]>0)|(history[:,3]>0)
    verify=(y>=0)&(t-4>=lo)&(t+5<hi)&active
    observed=y[verify,None]<=np.arange(4)
    used_echo=(echo[:,:,0]>=0)&(echo[:,:,1]>=0)&(t[:,None]>=lo)&(t[:,None]<hi)
    actual=echo[:,:,1]>0

    def by_day(values,mask):
        return np.bincount(day[mask],weights=values,minlength=ndays)

    def counts(binary):
        return np.column_stack([
            np.bincount(day,weights=(v&used_echo).sum(axis=1),minlength=ndays)
            for v in (binary&actual,binary&~actual,~binary&actual)])
    repeat=counts(echo[:,:,0]>0)
    support=by_day(np.ones(verify.sum()),verify)
    day_data={}
    results={}
    for i,(mode,blur) in enumerate(SPECS):
        raw=radar[:,i]
        x=np.column_stack([raw[:,:3],history])
        _,base=compare.base_probs(x,60)
        for strength in (False,True):
            p=softmax(np.log(base)+raw[:,3:4]@strength_fit,axis=1) if strength else base
            loss=((p[verify].cumsum(1)[:,:4]-observed)**2).mean(1)
            daily=by_day(loss,verify)
            for cutoff in (.5,.3):
                key=f"{mode}-blur{blur}-threshold{cutoff:g}-strength{int(strength)}"
                contingency=counts(raw[:,4:]>=cutoff)
                hit,fp,fn=contingency.sum(axis=0).astype(int)
                day_data[key]=(daily,contingency)
                results[key]=dict(mode=mode,blur=blur,threshold=cutoff,strength=strength,
                                  rps=float(loss.mean()),csi=float(hit/(hit+fp+fn)),
                                  hits=int(hit),false_alarms=int(fp),misses=int(fn))
    hits,fp,fn=repeat.sum(0).astype(int)
    reference="full-blur2-threshold0.5-strength0"
    out=dict(active_gauge_cases=int(verify.sum()),active_gauge_wet=int((y[verify]>0).sum()),
             radar_cases=int(used_echo.sum()),observed_echo=int((used_echo&actual).sum()),
             repeat=dict(csi=float(hits/(hits+fp+fn)),hits=int(hits),false_alarms=int(fp),misses=int(fn)),
             reference=reference,candidates=results)
    # Full-speed must reproduce the cohort, gauge model, and raw reference used in phase 44.
    prior=json.loads((HERE.parent/"44-spatial/scores.json").read_text())[split]
    previous=prior["stations"]["coast"]["60"]["frozen"]
    np.testing.assert_allclose(results[reference]["rps"],previous["rps"],atol=1e-8)
    assert previous["active"]==out["active_gauge_cases"]
    for pred,local in (("repeat",out["repeat"]),("advect",results[reference])):
        for original,computed in (("hit","hits"),("fp","false_alarms"),("fn","misses")):
            assert sum(site["60"][pred][original] for site in prior["grid"].values())==local[computed]
    return out,day_data,support,repeat


def choose(panel):
    candidates=panel["candidates"]
    ref=candidates[panel["reference"]]
    eligible=[k for k,v in candidates.items() if v["rps"]<ref["rps"]-1e-10
              and v["csi"]>max(ref["csi"],panel["repeat"]["csi"])+1e-10]
    return (min(eligible,key=lambda k:(candidates[k]["rps"],-candidates[k]["csi"]))
            if eligible else None)


def intervals(selected,reference,day_data,support,repeat):
    rng=np.random.default_rng(4501)
    n=len(support)
    starts=rng.integers(n,size=(5000,(n+1)//2))
    samples=np.stack([starts,(starts+1)%n],axis=2).reshape(5000,-1)[:,:n]
    loss,counts=day_data[selected]
    base_loss,base_counts=day_data[reference]
    def csi(c):
        combined=c[samples].sum(1)
        valid=combined.sum(1)>0
        return np.divide(combined[:,0],combined.sum(1),out=np.full(len(samples),np.nan),where=valid)
    def interval(values):
        x=values[np.isfinite(values)]
        return dict(draws=int(len(x)),lower=float(np.quantile(x,.025)),upper=float(np.quantile(x,.975)))
    n_gauge=support[samples].sum(1)
    delta=(loss-base_loss)[samples].sum(1)
    return dict(rps_minus_frozen=interval(np.divide(delta,n_gauge,out=np.full(len(samples),np.nan),where=n_gauge>0)),
                csi_minus_repeat=interval(csi(counts)-csi(repeat)),csi_minus_full=interval(csi(counts)-csi(base_counts)))


def run(from_cache=False):
    out_path=HERE/"motion-results.json"
    result={}
    compare,_=research_tools()
    for split in compare.DATES:
        if from_cache:
            with np.load(Path(tempfile.gettempdir())/("radar45-motion-v1-"+split+".npz")) as stored:
                data=tuple(stored[k] for k in ("scan","radar","echo"))
        else:
            data=acquire(split)
        panel,day_data,support,repeat=score_split(split,*data)
        result[split]=panel
        if split=="selection":
            selected=choose(panel)
            result["lock"]={"winner":selected,"fallback":panel["reference"]}
            # Persist the locked selection before accessing the confirmation labels.
            out_path.write_text(json.dumps(result,indent=1,allow_nan=False)+"\n")
        if selected is not None:
            panel["selected_intervals"]=intervals(selected,panel["reference"],day_data,support,repeat)
    out_path.write_text(json.dumps(result,indent=1,allow_nan=False)+"\n")


if __name__=="__main__":
    if sys.argv[1:]==["--cache"]:
        acquire_local_cache()
    elif sys.argv[1:] in ([],["--score-cache"]):
        run(from_cache=bool(sys.argv[1:]))
    else:
        raise SystemExit("Usage: motion.py [--cache|--score-cache]")
