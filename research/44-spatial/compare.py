"""Paired peak-rain and echo-motion verification on frozen chronological calendars."""
import hashlib
import json
from datetime import datetime
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent/"43-peak"),str(HERE.parent/"42-centered")]
from ground_truth import OFFSETS, labels
import trials
import fields

ZONE = ZoneInfo("Asia/Jerusalem")
COAST = (32.0580,34.7588)
DATES = {"selection":("2026-02-01","2026-03-01"),"confirmation":("2026-11-23","2026-12-07")}
LEADS = (15,30,60)
ARMS = {"frozen":[], "strength":[3], "persistence":[4], "both":[3,4]}


def midnight(day):
    return int(datetime.fromisoformat(day).replace(tzinfo=ZONE).timestamp()//60)


def base_probs(x,h):
    lock=base_probs.lock
    def branch(name):
        mu,sd,b=map(np.asarray,lock[str((h,name))])
        return softmax((trials.features(x,h,name)-mu)/sd @ b[1:]+b[0],axis=1)
    nonlinear=branch("nonlinear")
    return nonlinear,(nonlinear+branch("interaction"))/2


base_probs.lock=json.loads((HERE.parent/"43-peak/selection.json").read_text())["parameters"]


def fit_offset(base,z,y):
    obs=y[:,None]<=np.arange(4)
    def objective(flat):
        b=flat.reshape(z.shape[1],5)
        p=softmax(np.log(base)+z@b,axis=1)
        err=p.cumsum(1)[:,:4]-obs
        dp=np.column_stack([err[:,::-1].cumsum(1)[:,::-1],np.zeros(len(y))])/2
        grad=z.T@(p*(dp-(dp*p).sum(1,keepdims=True)))/len(y)+.002*b
        return (err**2).mean()+.001*(b**2).sum(),grad.ravel()
    res=minimize(objective,np.zeros(z.shape[1]*5),jac=True,method="L-BFGS-B",options={"gtol":1e-9})
    if not res.success:
        raise RuntimeError(res.message)
    return res.x.reshape(z.shape[1],5)


def train():
    panels=trials.data(labels,OFFSETS)["train"]
    scans=set(int(t)-h-10 for h,d in panels.items() for t in d["t"])
    scans=[s for s in scans if hashlib.sha256(str(s).encode()).digest()[0]<16]
    feats=fields.extract({"coast":COAST},scans)["coast"]
    fits={}
    for h,d in panels.items():
        keys=[(int(t)-h-10,h) for t in d["t"]]
        keep=np.array([k in feats for k in keys])
        rr=np.array([feats[k] for k in keys if k in feats])
        x,y=d["x"][keep],d["y"][keep]
        np.testing.assert_allclose(rr[:,:3],x[:,:3],atol=2e-5)
        _,base=base_probs(x,h)
        fits[h]={n:fit_offset(base,rr[:,cols],y).tolist() for n,cols in ARMS.items() if cols}
        print("training",h,len(y),flush=True)
    return fits


def gauge_array(obs):
    start=min(obs)
    mm=np.full(max(obs)-start+1,np.nan)
    for t,v in obs.items():
        mm[t-start]=v
    return start,mm


def storm_ids(mm):
    wet=np.flatnonzero(mm>0)
    missing=np.cumsum(~np.isfinite(mm))
    ids=np.zeros(len(mm),dtype=int)
    for i,group in enumerate(np.split(wet,np.flatnonzero((np.diff(wet)>360)|(np.diff(missing[wet])>0))+1),1):
        if len(group):
            ids[group[0]:group[-1]+1]=i
    return ids


def metrics(p,y,prev,active,storm,days):
    rps=((p.cumsum(1)[:,:4]-(y[:,None]<=np.arange(4)))**2).mean(1)
    risk=1-p[:,0]
    def avg(values,mask):
        return float(np.mean(values[mask])) if mask.any() else None
    wet=y>0
    return dict(n=len(y),active=int(active.sum()),wet=int((active&wet).sum()),rps=avg(rps,active),
                wet_rps=avg(rps,active&wet),dry_rps=avg(rps,active&~wet),
                calendar_rps=float(rps.mean()),brier=avg((risk-wet)**2,active),onset=avg(rps,active&wet&(prev==0)),
                stop=avg(rps,active&~wet&(prev>0)),forecast=avg(risk,active),observed=avg(wet,active),
                days={int(k):[int((active&(days==k)).sum()),float(rps[active&(days==k)].sum())]
                      for k in np.unique(days[active])},
                storms={int(k):[int((active&(storm==k)).sum()),avg(rps,active&(storm==k))]
                        for k in np.unique(storm[active]) if k>0})


def histories(mm,start,times,h,complete_blocks):
    issue=times-h
    if complete_blocks:
        issue=issue-(issue-20)%10
    return np.array([trials.dataset.gauge_features(mm,start,t) for t in issue])


def borrowed_gauge_models(target, gauges, times, raw, x, radar_only, h, reconciled):
    lat, lon, _ = gauges[target]
    east_per_degree=111.195*np.cos(np.radians(lat))
    # Convert image flow to local kilometers using the serving image georeference.
    from rain import EAST, WEST, NORTH, SOUTH
    km_x=(EAST-WEST)*east_per_degree/940
    km_y=(np.arcsinh(np.tan(np.radians(NORTH)))-np.arcsinh(np.tan(np.radians(SOUTH))))*6371*np.cos(np.radians(lat))/940
    best_weight=np.zeros(len(x))
    nearest_distance=np.full(len(x),np.inf)
    nearest=radar_only.copy()
    weighted=radar_only.copy()
    for name,(source_lat,source_lon,obs) in gauges.items():
        if name==target or not obs:
            continue
        start,mm=gauge_array(obs)
        blocks=name in reconciled
        gf=histories(mm,start,times,h,blocks)
        travel=(h+20+((times-h-20)%10 if blocks else 0))/5
        available=gf[:,3]==0
        _,borrowed=base_probs(np.column_stack([x[:,:3],gf]),h)
        dx,dy=(lon-source_lon)*east_per_degree,(lat-source_lat)*111.195
        distance=np.hypot(dx,dy)
        closer=available&(distance<nearest_distance)
        nearest[closer],nearest_distance[closer]=borrowed[closer],distance
        residual2=(dx-raw[:,5]*km_x*travel)**2+(dy+raw[:,6]*km_y*travel)**2
        w=np.exp(-residual2/18)
        better=available&(w>best_weight)
        weighted[better]=radar_only[better]+w[better,None]*(borrowed[better]-radar_only[better])
        best_weight[better]=w[better]
    return {"nearest_gauge":nearest,"motion_gauge":weighted}


def station_scores(site,gauges,feats,scans,h,lo,hi,fits,reconciled=frozenset()):
    obs=gauges[site][2]
    if not obs:
        return {"n":0}
    start,mm=gauge_array(obs)
    ts=np.array([s+h+10 for s in scans if (s,h) in feats and lo<=s+h+6 and s+h+15<hi],dtype=int)
    idx=ts-start
    y=labels(mm,idx)
    ts,idx,y=ts[y>=0],idx[y>=0],y[y>=0]
    if not len(y):
        return {"n":0}
    raw=np.array([feats[t-h-10,h] for t in ts])
    gf=histories(mm,start,ts,h,site in reconciled)
    x=np.column_stack([raw[:,:3],gf])
    active=(x[:,:3].max(1)>0)|(gf[:,1]>0)|(gf[:,3]>0)
    nonlinear,base=base_probs(x,h)
    models={"radar_only":nonlinear,"frozen":base}
    models.update(borrowed_gauge_models(site,gauges,ts,raw,x,nonlinear,h,reconciled))
    for arm,cols in ARMS.items():
        if cols:
            models[arm]=softmax(np.log(base)+raw[:,cols]@np.asarray(fits[h][arm]),axis=1)
    ids=storm_ids(mm)
    storm=ids[idx[:,None]+OFFSETS].max(1)
    prev=labels(mm,idx-5)
    day=(ts-lo)//1440
    scored={n:metrics(p,y,prev,active,storm,day) for n,p in models.items()}
    def local(epoch):
        return datetime.fromtimestamp(int(epoch)*60,ZONE).isoformat(timespec="minutes")
    scored["storm_times"]={int(k):[local(ts[active&(storm==k)].min()),local(ts[active&(storm==k)].max())]
                           for k in np.unique(storm[active]) if k>0}
    return scored


def echo_scores(feats,truth,scans,h,lo,hi):
    keys=[s for s in scans if (s,h) in feats and s in truth and s+10+h in truth and lo<=s+10+h<hi]
    y=np.array([truth[s+h+10] for s in keys],bool)
    out={}
    for name,values in (("repeat",[truth[s] for s in keys]),("advect",[feats[s,h][1]>=.5 for s in keys])):
        p=np.array(values,bool)
        hit,fp,fn=[int(v.sum()) for v in (p&y,p&~y,~p&y)]
        out[name]=dict(n=len(y),hit=hit,fp=fp,fn=fn,csi=hit/(hit+fp+fn) if hit+fp+fn else None)
    return out


def run(gauges, reconciled, fits, extract_calendar=None):
    locations={k:(a,b) for k,(a,b,_) in gauges.items()}
    coast=next(k for k,(a,b) in locations.items() if np.allclose((a,b),COAST,atol=.0001))
    lattice={f"grid_{i}_{j}":(32.08+2*j/111.195,34.78+2*i/(111.195*np.cos(np.radians(32.08))))
             for i in (-1,0,1) for j in (-1,0,1)}
    result={}
    for split,(a,b) in DATES.items():
        lo,hi=midnight(a),midnight(b)
        # Quarter-hour issues, including the buffer needed for targets at the start of a calendar.
        scans=list(range(lo-70,hi-10,15))
        sites={**locations,**lattice}
        if extract_calendar is None:
            features=fields.extract(sites,scans)
            truth=fields.echoes(lattice,{t for s in scans for t in (s,s+25,s+40,s+70)})
        else:
            features,truth=extract_calendar(split)
            if set(features)!=set(sites) or set(truth)!=set(lattice):
                raise ValueError("Station and grid inventory changed")
        station={k:{h:station_scores(k,gauges,features[k],scans,h,lo,hi,fits) for h in LEADS}
                 for k,(_,_,obs) in gauges.items()}
        grid={k:{h:echo_scores(features[k],truth[k],scans,h,lo,hi) for h in LEADS} for k in lattice}
        filled={k for k in gauges if len(reconciled[k][2])>len(gauges[k][2])}
        sensitivity={k:{h:station_scores(k,reconciled,features[k],scans,h,lo,hi,fits,reconciled=filled) for h in LEADS}
                     for k in reconciled}
        result[split]={"stations":station,"reconciled_stations":sensitivity,"grid":grid}
        if split=="selection":
            winner=min(ARMS,key=lambda n:np.mean([station[coast][h][n]["rps"] for h in LEADS]))
            (HERE/"lock.json").write_text(json.dumps(dict(winner=winner,fits=fits),indent=1)+"\n")
    (HERE/"scores.json").write_text(json.dumps(result,indent=1,allow_nan=False)+"\n")


if __name__=="__main__":
    from sites import load_gauges
    run(load_gauges(),load_gauges(reconciled=True),train())
