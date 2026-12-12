"""Compare exact off-grid radar probabilities and characterize newly sampled rain minutes."""
from datetime import date
import csv
import gzip
import json
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
R=HERE.parent
sys.path.insert(0,str(R/"25-onset"))
import minute_sensitivity as audit

def collect(period):
    lo,hi,archive,_=audit.PERIODS[period]
    obs=audit.station_archive(archive)
    cases=[];seen=set()
    with gzip.open(R/f"21-long/{period}-raw.csv.gz","rt") as f:
        for r in csv.DictReader(f):
            if r["horizon"]!="30" or r.get("supported","1")!="1":continue
            center=audit.g.issue_time(r["scan"])+15*audit.g.MINUTE
            times=[center+d*audit.g.MINUTE for d in range(-2,3)]
            if not all(lo<=t.astimezone(audit.g.ZONE).date().isoformat()<hi and t in obs for t in times):continue
            forecasts=[]
            for d,t in zip(range(-2,3),times):
                if t in seen:raise ValueError("Overlapping queries")
                seen.add(t)
                other=20 if d<0 else 35
                frac=d/(other-25)
                x={k:(1-frac)*float(r[k+"25"])+frac*float(r[k+str(other)]) for k in ("growth","live")}
                forecasts.append(dict(horizon=15,**x))
            g=audit.g.base(forecasts,"finalist");l=audit.g.base(forecasts,"reference")
            for i,t in enumerate(times):
                window=[obs.get(t+j*audit.g.MINUTE) for j in range(-10,11) if j]
                iso=-1 if None in window else int(obs[t]>0 and not any(window))
                cases.append((t.astimezone(audit.g.ZONE).date().toordinal(),i-2,int(obs[t]>0),iso,g[2],g[i],l[i],forecasts[i]["growth"]))
    return np.array(cases)

def summarize(a):
    days,phase,y,iso,anchor,p,live=a[:,:7].T
    def metrics(q):
        loss=(q-y)**2
        return dict(brier=float(loss.mean()),nll=float(-np.mean(np.where(y,np.log(q),np.log1p(-q)))),
                    probability=float(q.mean()),wet_error=float((loss*y).mean()),dry_error=float((loss*(1-y)).mean()))
    gain=(anchor-y)**2-(p-y)**2
    total=np.zeros((5000,3))
    rng=np.random.default_rng(281)
    years=np.array([date.fromordinal(int(d)).year for d in days])
    for year in np.unique(years):
        m=year==years;b=((days[m]-days[m].min())//2).astype(int)
        sums=np.column_stack([np.bincount(b,weights=v) for v in (gain[m],(anchor[m]-y[m])**2,np.ones(m.sum()))])
        total+=sums[rng.integers(len(sums),size=(5000,len(sums)))].sum(axis=1)
    return dict(n=len(a),wet=int(y.sum()),wet_dates=len(set(days[y==1])),isolated=int((iso==1).sum()),
        isolated_dates=len(set(days[iso==1])),unknown_window=int((iso<0).sum()),changed=int((p!=anchor).sum()),
        anchor=metrics(anchor),interpolated=metrics(p),live=metrics(live),gain_ci=np.quantile(total[:,0]/total[:,2],[.025,.975]).tolist(),
        skill_ci=np.quantile(total[:,0]/total[:,1],[.025,.975]).tolist())

def main():
    parts=[collect(k) for k in audit.PERIODS]
    out={}
    for k,a in zip([*audit.PERIODS,"pooled"],[*parts,np.vstack(parts)],strict=True):
        out[k]={name:summarize(a[mask]) for name,mask in (("on_grid",a[:,1]==0),("off_grid",a[:,1]!=0),("all",np.ones(len(a),bool)))}
    controls={}
    for name,data in zip([*audit.PERIODS,"pooled"],[*parts,np.vstack(parts)],strict=True):
        cube=data.reshape(-1,5,data.shape[1])
        if not np.all(cube[:,:,1]==np.arange(-2,3)):
            raise ValueError("Misordered radar queries")
        controls[name]={}
        for arm,ref in (("mirror",cube[:,::-1,5]),("same_mean",np.broadcast_to(cube[:,:,[5]][:,[0,1,3,4],:].mean(axis=1),cube[:,:,5].shape))):
            tmp=cube.copy()
            tmp[:,:,4]=ref
            flat=tmp.reshape(data.shape)
            controls[name][arm]=summarize(flat[flat[:,1]!=0])
    from tournament import predict
    frozen=json.loads((R/"07-point/phase-model-lock.json").read_bytes())
    if frozen["winner"]!="phase_radar":
        raise ValueError("Unexpected historical challenger")
    challengers={}
    for name,data in zip(audit.PERIODS,parts,strict=True):
        tmp=data.copy();tmp[:,4]=tmp[:,5]
        tmp[:,5]=predict([dict(age=10,horizon=15,features=dict(growth=x)) for x in tmp[:,7]],frozen["model"])
        challengers[name]=tmp
    out_phase={k:{mode:summarize(a[m]) for mode,m in (("off_grid",a[:,1]!=0),("all",np.ones(len(a),bool)))}
               for k,a in [*challengers.items(),("pooled",np.vstack(list(challengers.values())))]}
    (HERE/"frozen-phase.json").write_text(json.dumps(out_phase,indent=2,allow_nan=False)+"\n")
    (HERE/"controls.json").write_text(json.dumps(controls,indent=2,allow_nan=False)+"\n")
    (HERE/"grid.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    for key,v in out.items():
        for mode in ("off_grid","on_grid"):
            m=v[mode]
            print(key,mode,m["n"],m["wet"],m["isolated"],m["isolated_dates"],1-m["interpolated"]["brier"]/m["anchor"]["brier"],m["skill_ci"])
if __name__=="__main__":main()
