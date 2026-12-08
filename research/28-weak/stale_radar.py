"""Replay a radar scan aged fifteen minutes when the scheduled ten-minute-old sequence is missing."""
import csv
import gzip
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit

HERE = Path(__file__).resolve().parent
R = HERE.parent
sys.path.insert(0, str(R / "23-persistence"))
from gauge_backup import CLIMATE, PERIODS, g, station_archive


def read(path):
    with gzip.open(path,"rt") as f:
        return list(csv.DictReader(f))


def interval(group):
    # Each calendar is resampled separately so the January-March archive mix stays fixed.
    rng=np.random.default_rng(280)
    sums=np.zeros((5000,3))
    for cases in group:
        if not cases:
            continue
        day=np.array([v["day"] for v in cases])
        blocks=np.zeros(((day.max()-day.min())//2+1,3))
        scores=np.array([[v["old_loss"],v["prior_loss"],1] for v in cases])
        np.add.at(blocks,(day-day.min())//2,scores)
        ix=rng.integers(len(blocks),size=(5000,len(blocks)))
        sums+=blocks[ix].sum(axis=1)
    use=sums[:,2]>0
    return np.quantile(1-sums[use,0]/sums[use,1],[.025,.975]).tolist()


def collect(period, withheld=False):
    lo,hi,archive,folder=PERIODS[period]
    obs=station_archive(archive)
    raw=[r for r in read(R/"21-long"/f"{period}-raw.csv.gz") if r["horizon"]=="30"]
    clock=raw if period=="february" else read(R/folder/"predictions.csv.gz")
    states={g.issue_time(r["scan"]):r["supported"]=="1" for r in clock}
    fields={g.issue_time(r["scan"]):r for r in raw if r.get("supported","1")=="1"}
    prior=float(expit(CLIMATE["maps"]["10/15"]["beta"][0]))
    totals=dict(clock=0,absent=0,absent_wet=0,prior_complete=0,prior_origin_outside=0)
    cases=[]
    for issue,supported in states.items():
        target=issue+15*g.MINUTE
        day=target.astimezone(g.ZONE).date()
        if not lo<=day.isoformat()<hi or target not in obs:continue
        totals["clock"]+=1
        if supported!=withheld:continue
        totals["absent"]+=1
        wet=int(obs[target]>0)
        totals["absent_wet"]+=wet
        earlier=issue-5*g.MINUTE
        if earlier not in states:
            totals["prior_origin_outside"]+=1
            continue
        if not states[earlier]:continue
        totals["prior_complete"]+=1
        if earlier not in fields:continue
        row=fields[earlier]
        raw30=(float(row["growth25"])+float(row["growth35"]))/2
        prob=float(g.base([dict(horizon=15,growth=raw30)],"finalist")[0])
        if withheld and issue not in fields:continue
        fresh=float(g.base([dict(horizon=15,growth=float(fields[issue]["growth25"]))],"finalist")[0]) if withheld else None
        cases.append(dict(target=target.astimezone(g.ZONE).isoformat(),day=day.toordinal(),wet=wet,
                          fresh=fresh,probability=prob,prior=prior,old_loss=(prob-wet)**2,prior_loss=(prior-wet)**2))
    return totals,cases


def summarize(groups):
    cases=[x for group in groups for x in group]
    if not cases:return dict(n=0)
    y=np.array([x["wet"] for x in cases])
    p=np.array([x["probability"] for x in cases])
    c=np.array([x["prior"] for x in cases])
    a=np.mean((p-y)**2);b=np.mean((c-y)**2)
    return dict(n=len(y),wet=int(y.sum()),wet_dates=len({r["day"] for r in cases if r["wet"]}),brier=a,
                ref_brier=b,skill=1-a/b,skill_ci=interval(groups),nll=float(-np.log(np.where(y,p,1-p)).mean()),
                ref_nll=float(-np.log(np.where(y,c,1-c)).mean()),mean_p=p.mean(),reference=c.mean(),
                wet_contribution=float(((p-y)**2*y).mean()),dry_contribution=float(((p-y)**2*(1-y)).mean()))


if __name__=="__main__":
    out={};groups=[]
    for period in PERIODS:
        totals,cases=collect(period);groups.append(cases)
        out[period]=dict(clock=totals,score=summarize([cases]),cases=cases)
    out["pooled"]=summarize(groups)
    simulations=[collect(period,withheld=True)[1] for period in PERIODS]
    out["withheld_scan_control"]=summarize(simulations)
    versus_fresh=[[dict(r,prior=r["fresh"],prior_loss=(r["wet"]-r["fresh"])**2) for r in group] for group in simulations]
    out["withheld_scan_vs_fresh"]=summarize(versus_fresh)
    print("withheld",out["withheld_scan_control"],out["withheld_scan_vs_fresh"])
    (HERE/"stale-radar.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    for k in PERIODS:print(k,out[k]["clock"],out[k]["score"])
    print(out["pooled"])
