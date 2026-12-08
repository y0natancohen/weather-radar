"""Replay dry-case sampling designs on the complete supported hourly evaluation."""
import csv
import gzip
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
POINT=HERE.parent/'07-point'
sys.path.insert(0,str(HERE.parent/'08-point'))
import curves
import mixtures
from judge import load_csv
from observations import load_minutes

LOCK=json.loads((HERE.parent/'08-point/curves-lock.json').read_text())
def predictions(rows):
    return mixtures.base(rows,'finalist'),curves.predict(rows,LOCK)

def audit(rows,seed):
    rng=np.random.default_rng(seed)
    p,q=predictions(rows)
    y=np.array([r['y'] for r in rows])
    loss=(p-y)**2
    d=loss-(q-y)**2
    dry=np.flatnonzero(y==0)
    wet=np.flatnonzero(y==1)
    n=len(dry);k=max(3,round(n/30))
    # Choose strata without the observed outcome loss. Each design measures the same dry population.
    ordered=dry[np.argsort(p[dry],kind='stable')]
    top=max(1,int(np.ceil(n*.1)))
    strata=[ordered[:-top],ordered[-top:]]
    def draw(group,count):
        return len(group)*np.mean(d[rng.choice(group,count,replace=False)])
    actual=d.sum()
    estimates={}
    for method in ('random','risk_stratified','disagreement_stratified'):
        if method=="disagreement_stratified":
            ordered=dry[np.argsort(np.abs(p[dry]**2-q[dry]**2),kind="stable")]
            strata=[ordered[:-top],ordered[-top:]]
        delta=[]
        for _ in range(3000):
            if method=='random':dry_sum=draw(dry,k)
            else:dry_sum=draw(strata[0],k//2)+draw(strata[1],k-k//2)
            delta.append((d[wet].sum()+dry_sum)/len(rows))
        err=np.array(delta)-d.mean()
        estimates[method]=dict(rmse=float(np.sqrt(np.mean(err**2))),bias=float(err.mean()),
            wrong_sign=float(np.mean(np.sign(delta)!=np.sign(actual))),gain_range=np.quantile(delta,[.025,.975]).tolist())
    return dict(n=len(rows),wet=len(wet),dry_sample_budget=k,full_gain=float(d.mean()),full_skill=float(actual/loss.sum()),
                growth_brier=float(loss.mean()),candidate_brier=float(np.mean((q-y)**2)),simulations=estimates)

def main():
    gauge=load_minutes(POINT/'cache/gauge')
    groups={}
    supported=json.loads((POINT/"cache/calendar/supported.json").read_text())
    split_by_scan={s:k for k,v in supported.items() for s in v}
    features={}
    for path in [POINT/"cache/calendar/hourly-features.csv",POINT/"february-features.csv.gz",POINT/"november-features.csv.gz"]:
        with (gzip.open(path,"rt") if path.suffix==".gz" else path.open()) as f:
            for r in csv.DictReader(f):
                if r["scan"] not in split_by_scan:continue
                h=int(r["scan_lead"])-10
                if h not in (5,10,15,30,60):continue
                features[r["scan"],h]=r
    for (scan,h),r in sorted(features.items()):
        t=datetime.strptime(scan,"%Y%m%d%H%M").replace(tzinfo=mixtures.TZ)+timedelta(minutes=h+10)
        row=dict(r,horizon=h,y=int(gauge[t]>0),live=float(r["live"]),growth=float(r["growth"]))
        groups.setdefault((split_by_scan[scan],h),[]).append(row)
    for (split,h),rows in groups.items():
        assert len(rows)==len(supported[split])
    result={k+'_'+str(h):audit(rows,42+h) for (k,h),rows in groups.items()}
    from judge_point import gain_intervals
    blocks=[]
    for split,start,days in [('february','2026-02-01',28),('november','2026-11-23',14)]:
        rows=groups[split,15];p,q=predictions(rows);a=np.zeros((days//2,4))
        for r,g,c in zip(rows,p,q):
            t=datetime.strptime(r['scan'],'%Y%m%d%H%M')+timedelta(minutes=25)
            day=(t-datetime.fromisoformat(start)).days
            a[day//2]+=[1,(g-r['y'])**2,0,(c-r['y'])**2]
        blocks.append(a)
    pooled=gain_intervals(blocks)['reference']
    drops={}
    for name in ('new-epoch.csv.gz','panel.csv.gz'):
        rows=load_csv(HERE.parent/'08-point'/name)
        for split in sorted({r['split'] for r in rows}):
            sub=[r for r in rows if r['split']==split and r['horizon']==15 and (name=='new-epoch.csv.gz' or r['sampling']=='enriched')]
            p,q=predictions(sub)
            y=np.array([r['y'] for r in sub]);w=np.array([r['w'] for r in sub])
            ref=w*(p-y)**2;delta=ref-w*(q-y)**2
            ix=np.flatnonzero((w>1)&(y==0))
            omitted=(delta.sum()-delta[ix])/(ref.sum()-ref[ix])
            drops[split]=dict(skill=float(delta.sum()/ref.sum()),min_leave_one_dry_out=float(min(omitted)),
                              max_leave_one_dry_out=float(max(omitted)),n_dry_checked=len(ix),
                              reversals=int(sum(np.sign(omitted)!=np.sign(delta.sum()))))
    (HERE/'results.json').write_text(json.dumps(dict(hourly=result,influence=drops,pooled_15=pooled),indent=2,allow_nan=False))
    print({k:v for k,v in result.items() if k.endswith('_15')});print(drops)
if __name__=='__main__':main()
