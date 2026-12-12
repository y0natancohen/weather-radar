"""Chronologically split experiment for measurable coastal rain intensity."""
import csv
from datetime import datetime
import gzip
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"32-maximum"))
import run as prior
from rolling import dry_control
import candidates

SPLITS = dict(train=("2023-12-01","2025-12-29"), selection=("2026-01-01","2026-03-29"),
              confirmation=("2026-04-01","2026-12-09"))


def gauge_inputs():
    with gzip.open(prior.HERE/"gauge.csv.gz","rt") as f:
        obs = {prior.minute(datetime.fromisoformat(r["target"])): float(r["mm"]) for r in csv.DictReader(f)}
    start = min(obs)
    mm = np.full(max(obs)-start+1, np.nan)
    for t,v in obs.items():
        mm[t-start] = v
    wet = np.flatnonzero(mm>0)
    missing = np.cumsum(~np.isfinite(mm))
    new = np.r_[True,(np.diff(wet)>360) | (np.diff(missing[wet])>0)]
    storm = dict(zip(wet+start,np.cumsum(new),strict=True))
    return mm,start,storm


def load():
    mm,start,storm = gauge_inputs()
    groups = {k:[] for k in SPLITS}
    bounds = {k:tuple(map(prior.midnight,ds)) for k,ds in SPLITS.items()}
    with gzip.open(prior.HERE/"pairs.csv.gz","rt") as f:
        for r in csv.DictReader(f):
            if r["lead_minutes"] != "15" or r["scan_age_minutes"] != "10":
                continue
            t = prior.minute(datetime.fromisoformat(r["target_utc"]))
            cutoff = t-35
            split = next((k for k,(lo,hi) in bounds.items() if cutoff-59>=lo and t+2<hi),None)
            if split is None:
                continue
            y = prior.NAMES.index(r["class"])
            i = cutoff-start
            window = mm[i-59:i+1] if i>=59 else []
            recent = [0.,0.,0.,1.]
            if len(window)==60 and np.isfinite(window).all():
                tips=np.flatnonzero(window>0)
                recent=[window[-15:].sum(),window.sum(),59-int(tips[-1]) if len(tips) else 61,0.]
            x=[float(r[k]) for k in ("growth","live","max5")]+recent
            groups[split].append((t,y,storm[t] if y else 0,1. if y else (64. if dry_control(t) else 0.),x))
    out={}
    for k,rows in groups.items():
        t,y,g,w,x=zip(*rows,strict=True)
        out[k]=tuple(map(np.asarray,(t,y,g,w,x)))
    return out


def score(p,y,w):
    return float(np.average(prior.ranked_errors(p,y).mean(axis=1),weights=w))


def boot_gain(a,b):
    rng=np.random.default_rng(3301)
    ids=rng.integers(len(a),size=(5000,len(a)))
    base=b[ids].sum(axis=1)
    return np.quantile(1-a[ids].sum(axis=1)[base>0]/base[base>0],[.025,.975]).tolist()


def metrics(p,ref,t,y,g,w):
    a,b=[prior.ranked_errors(v,y).mean(axis=1) for v in (p,ref)]
    date_ids=np.array([datetime.fromtimestamp(int(stamp)*60,prior.LOCAL).date().toordinal() for stamp in t])
    week=(date_ids-datetime.fromisoformat(SPLITS['confirmation'][0]).date().toordinal())//7
    week-=week.min()
    week_sums=[np.bincount(week,weights=w*v) for v in (a,b)]
    low=(y==1)|(y==2)
    z=(y[low]==1)
    conditional=[np.mean((v[low,1]/v[low,1:3].sum(axis=1)-z)**2) for v in (p,ref)]
    events=[]
    for eid in np.unique(g[g>0]):
        take=g==eid
        events.append(dict(storm=int(eid),first_matched=datetime.fromtimestamp(int(t[take].min())*60,prior.LOCAL).isoformat(),n=int(take.sum()),class_counts=prior.counts(y[take]).tolist(),gain=float((b[take]-a[take]).mean())))
    target=np.eye(5)[y]
    cbs=[np.average((v-target)**2,weights=w,axis=0) for v in (p,ref)]
    return dict(n=len(y),counts=prior.counts(y).tolist(),storms=len(events),storms_improved=sum(e['gain']>1e-12 for e in events),
                storms_worse=sum(e['gain']< -1e-12 for e in events),storm_detail=events,reference=score(ref,y,w),rps=score(p,y,w),
                skill=1-w.dot(a)/w.dot(b),ci=boot_gain(*week_sums),brier=pairs(cbs),low_pair_brier=pairs(conditional),
                low_pair_counts=[int(sum(y==k)) for k in (1,2)],
                low_pair_storms=len(np.unique(g[low])),mean_predicted=np.average(p,weights=w,axis=0).tolist(),
                measured=np.average(target,weights=w,axis=0).tolist())


def pairs(values):
    return {key:np.asarray(v).tolist() for key,v in zip(("challenger","champion"),values,strict=True)}


def main():
    batch=load()
    split_storms=[set(data[2][data[2]>0]) for data in batch.values()]
    if any(a & b for i,a in enumerate(split_storms) for b in split_storms[i+1:]):
        raise ValueError("A storm spans experiment splits")
    coeff=json.loads((prior.HERE/"model.json").read_bytes())['growth_coefficients']['15']
    base=np.array(prior.old_training()['baseline']['15'][1:])
    base/=base.sum()
    def predictions(X, fitted):
        q=prior.growth_probability(X[:,0],coeff)
        p=candidates.predict(fitted,X,q,base)
        p["incumbent"]=np.column_stack((1-q,q[:,None]*base))
        for v in p.values():
            prior.ranked_errors(v,np.zeros(len(q),dtype=int))
        return p
    _,y,_,w,X=batch['train']
    take=w>0
    fitted=candidates.fit(X[take],y[take],prior.growth_probability(X[take,0],coeff),w[take],base)
    _,ys,_,ws,Xs=batch['selection']; chosen=ws>0
    ps=predictions(Xs[chosen],fitted)
    ranks={k:score(v,ys[chosen],ws[chosen]) for k,v in ps.items()}
    key=min((k for k in ranks if k!='incumbent' and not np.array_equal(ps[k],ps['incumbent'])),key=ranks.__getitem__)
    lock=dict(candidate=key,selection=ranks,training_counts=prior.counts(y[take]).tolist(),
              selection_counts=prior.counts(ys[chosen]).tolist(),selection_gain=1-ranks[key]/ranks['incumbent'])
    dest=HERE/'selection.json'
    encoded=json.dumps(lock,indent=2,allow_nan=False)+'\n'
    if dest.exists() and dest.read_text()!=encoded:
        raise ValueError("Selection lock differs")
    dest.write_text(encoded)
    (HERE/'candidate-fit.json').write_text(json.dumps(dict(selected=key,model=fitted,wet_coefficients=coeff),
                                                     indent=2,allow_nan=False)+'\n')
    t,y,g,w,X=batch['confirmation']
    p=predictions(X,fitted)
    out={}
    for design,weights in [('primary',w),('all_supported',np.ones(len(y)))]:
        mask=weights>0
        out[design]=metrics(p[key][mask],p['incumbent'][mask],t[mask],y[mask],g[mask],weights[mask])
    with gzip.open(HERE/'heldout.csv.gz','wt') as f:
        writer=csv.writer(f)
        writer.writerow(['target_local','storm_id','design_weight','class']+
                        [model+'_'+k for model in ('champion','challenger') for k in prior.NAMES])
        for tt,gg,ww,yy,old,new in zip(t,g,w,y,p['incumbent'],p[key],strict=True):
            writer.writerow([datetime.fromtimestamp(int(tt)*60,prior.LOCAL).isoformat(),gg,ww,
                             prior.NAMES[yy],*old,*new])
    (HERE/'confirmation.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print(key,lock['selection_gain'],out['primary']['skill'],out['primary']['ci'])


if __name__=='__main__':
    main()
