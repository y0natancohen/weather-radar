"""Fit a delayed-gauge-only ordinal fallback and replay complete protected calendars."""
import csv
from datetime import datetime
import gzip
import json

import numpy as np

import run as radar

HISTORY = 60
CLIMATE = 3*1440
DELAY = 20
SHRINK = 100
GROUPS = 65


def load_ticks():
    info = json.loads((radar.HERE/"gauge-inventory.json").read_text())
    first, last = (radar.minute(datetime.fromisoformat(info[k])) for k in ("first_utc","last_utc"))
    ticks = np.full(last-first+1, -1, dtype=np.int16)
    with gzip.open(radar.HERE/"gauge.csv.gz","rt") as f:
        for row in csv.DictReader(f):
            n = radar.minute(datetime.fromisoformat(row["target"]))-first
            mm = float(row["mm"])
            q = round(10*mm)
            if abs(mm*10-q)>1e-6 or q<0 or ticks[n]>=0:
                raise ValueError("Invalid gauge increment or duplicate")
            ticks[n] = q
    return first,ticks


def window_sum(values, width):
    pref = np.r_[0,np.cumsum(values,dtype=np.int64)]
    sums = np.zeros(len(values),dtype=np.int64)
    sums[width-1:] = pref[width:]-pref[:-width]
    return sums


def history_groups(ticks):
    # At issue i only the group ending at i-DELAY is observable.
    n = len(ticks)
    valid = ticks >= 0
    wet = ticks > 0
    ready = window_sum(valid,HISTORY) == HISTORY
    ages = np.arange(n) - np.maximum.accumulate(np.where(wet,np.arange(n),-100000))
    recency = np.searchsorted([10,30,59],ages,side="left")
    depth = np.searchsorted([0,2,9],window_sum(np.maximum(ticks,0),HISTORY),side="left")
    prior = np.full(n,3,dtype=np.int8)
    prior_n = window_sum(valid,CLIMATE)[:-HISTORY]
    prior_w = window_sum(wet,CLIMATE)[:-HISTORY]
    climate = np.where(prior_w==0,0,np.where(prior_w < .01*prior_n,1,2))
    prior[HISTORY:] = np.where(prior_n>=.8*CLIMATE,climate,3)
    return np.where(ready, 1+(recency*4+depth)*4+prior,0).astype(np.uint8)


def table(groups, y):
    joint = np.bincount(groups.astype(int)*5+y,minlength=GROUPS*5).reshape(GROUPS,5)
    prior = (joint.sum(axis=0)+0.5)/(joint.sum()+2.5)
    tab = (joint + SHRINK*prior)/(joint.sum(axis=1)[:,None]+SHRINK)
    tab[0] = prior
    return prior,tab,joint


def forecast(fitted, horizon, group):
    """For an issue at i use the history group evaluated at i minus the reporting delay."""
    return fitted[str(horizon)]["probabilities"][group]


def score(y, p, b, g, t, day0):
    pe = radar.ranked_errors(p, y)
    be = radar.ranked_errors(b, y)
    loss = np.column_stack((pe.mean(axis=1),be.mean(axis=1)))
    day = np.array([datetime.fromtimestamp(int(ti)*60,radar.LOCAL).date().toordinal() for ti in t])
    count = np.bincount(y,minlength=5).tolist()
    bins = (day-day0)//2
    block = np.zeros((int(max(bins))+1,2))
    np.add.at(block,bins,loss)
    def compare(sel):
        if not np.any(sel):
            return {"n":0}
        avg = loss[sel].mean(axis=0)
        return dict(n=int(sel.sum()),rps=float(avg[0]),baseline_rps=float(avg[1]),skill=float(1-avg[0]/avg[1]))
    all_rows = compare(np.ones(len(y),dtype=bool))
    onehot = np.eye(5)[y]
    return dict(**all_rows, target_counts=count,dates_per_class=[len(set(day[y==k])) for k in range(5)],
                mean_probabilities=p.mean(axis=0).tolist(),
                class_brier=((p-onehot)**2).mean(axis=0).tolist(),
                baseline_class_brier=((b-onehot)**2).mean(axis=0).tolist(),
                complete_prior_hour=compare(g!=0), missing_prior_hour=compare(g==0),
                days=sorted(set(map(int,day)))),block


def bootstrap(panels):
    rng=np.random.default_rng(3255)
    draw=np.zeros((2000,2))
    for series in panels:
        draw += series[rng.integers(len(series),size=(len(draw),len(series)))].sum(axis=1)
    return np.quantile(1-draw[:,0]/draw[:,1],[.025,.975]).tolist()


def main():
    start,ticks = load_ticks()
    state = history_groups(ticks)
    y = radar.labels(ticks)
    n = len(y)
    clock = start+np.arange(n)
    result = dict(classes=radar.NAMES, input_delay_minutes=DELAY, history_minutes=HISTORY,
                  climate_minutes=CLIMATE, minimum_climate_coverage=.8, shrink_pseudo_minutes=SHRINK,
                  model={}, training={}, panels={}, pooled={})
    for lead in radar.HORIZONS:
        k = str(lead)
        lag = lead+DELAY
        group = np.zeros(n,dtype=np.uint8)
        group[lag:]=state[:-lag]
        starts = clock-lag-HISTORY-CLIMATE+1
        pooled = []
        bs = []
        for name,(lo, hi) in list(radar.TEST.items())+[("final",(clock[-1]+1,None))]:
            cutoff = lo-60 if name!="final" else lo
            train=(y>=0)&radar.training_mask(starts,clock+2,cutoff)
            prior,tab,joint = table(group[train],y[train])
            result["training"].setdefault(name,{})[k] = dict(n=int(train.sum()),
                target_counts=joint.sum(axis=0).tolist(),missing_history=int(joint[0].sum()))
            if name=="final":
                result["model"][k] = dict(probabilities=tab.tolist(),frequencies=prior.tolist())
                continue
            sample=(y>=0)&(clock-2>=lo)&(clock+2<hi)
            t=clock[sample]
            g=group[sample]
            yy=y[sample]
            p=tab[g]
            b=np.broadcast_to(prior,p.shape)
            a,blocks=score(yy,p,b,g,t,datetime.fromtimestamp(lo*60,radar.LOCAL).date().toordinal())
            a["scheduled_minutes"]=int(hi-lo)
            a["missing_label_or_boundary"]=int(hi-lo-len(t))
            a["skill_ci95"]=bootstrap([blocks])
            result["panels"].setdefault(name,{})[k]=a
            bs.append(blocks)
            pooled.append((yy,p,b,g,t))
        yy,p,b,g,t=(np.concatenate(z) for z in zip(*pooled,strict=True))
        a,_=score(yy,p,b,g,t,datetime.fromtimestamp(t.min().item()*60,radar.LOCAL).date().toordinal())
        a["skill_ci95"]=bootstrap(bs)
        result["pooled"][k]=a
        if not np.allclose(p.sum(axis=1),1) or not np.isfinite(p).all():
            raise ValueError("Invalid probabilities")
    dest=radar.HERE/"gauge-backup.json"
    tmp=dest.with_suffix(".part")
    tmp.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    tmp.replace(dest)


if __name__=="__main__":
    main()
