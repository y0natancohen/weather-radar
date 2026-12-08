"""Reuse a scheduled previous forecast only when its verification timestamp matches."""
import csv
from datetime import datetime, timedelta
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
FORWARD = HERE.parent/"16-forward"
sys.path.insert(0,str(HERE.parent/"11-gauge"))
from trial import base, load_minutes
from judge_point import ZONE, gain_intervals
from tournament import predict

PERIODS = {"january":("2026-01-19","2026-02-01"),"march":("2026-03-01","2026-03-16")}
MINUTE = timedelta(minutes=1)


def summarize(rows, climate, horizon):
    if not rows:
        return dict(n=0)
    y = np.array([r["wet"] for r in rows])
    p = np.array([r["older"] for r in rows])
    fresh = all(r["fresh"] is not None for r in rows)
    q = np.array([r["fresh"] for r in rows]) if fresh else np.full(len(p),climate)
    losses = np.column_stack((np.ones(len(p)), (climate-y)**2, (q-y)**2, (p-y)**2))
    blocks = []
    for period,(a,b) in PERIODS.items():
        start,end = datetime.fromisoformat(a).date(),datetime.fromisoformat(b).date()
        block = np.zeros((((end-start).days+1)//2,4))
        take = [i for i,r in enumerate(rows) if r["period"]==period]
        if take:
            idx = [(rows[i]["target"].date()-start).days//2 for i in take]
            np.add.at(block,idx,losses[take])
            blocks.append(block)
    gains = gain_intervals(blocks)
    metrics = dict(n=len(rows),wet=int(y.sum()),wet_days=len({r["target"].date() for r in rows if r["wet"]}),
        brier_older=losses[:,3].mean(),brier_climate=losses[:,1].mean(),
        nll_older=float(-np.log(np.where(y,p,1-p)).mean()), forecast_mean=p.mean(),
        observed=y.mean(),gain_vs_climate=gains["reference"])
    if fresh:
        metrics.update(brier_fresh=losses[:,2].mean(),gain_vs_fresh=gains["climatology"])
    if horizon==10:
        live=np.array([r["live"] for r in rows])
        metrics["brier_older_live"]=float(np.mean((y-live)**2))
    return metrics


def main():
    path=FORWARD/"predictions.csv.gz"
    locked=json.loads((FORWARD/"results.json").read_text())
    if sha256(path.read_bytes()).hexdigest()!=locked["predictions_sha256"]:
        raise ValueError("Forward prediction archive differs from locked evaluation")
    obs=load_minutes(cache=FORWARD/"cache/gauge")
    lock=json.loads((HERE.parent/"07-point/lock.json").read_text())
    with gzip.open(path,"rt") as stream:
        source=list(csv.DictReader(stream))
    past={(r["period"],r["scan"]):r for r in source}
    summary={}
    for h in (5,10):
        climate=float(predict([dict(age=10,horizon=h,features={})],lock["climatology"])[0])
        rows=[]
        counts={k:dict(eligible=0,missing=0,missing_wet=0) for k in PERIODS}
        for r in source:
            period=r["period"]
            scan=datetime.strptime(r["scan"],"%Y%m%d%H%M").replace(tzinfo=ZONE)
            target=scan+(10+h)*MINUTE
            if target.date()>=datetime.fromisoformat(PERIODS[period][1]).date():
                continue
            y=int(obs[target]>0)
            counts[period]["eligible"]+=1
            missing=r["supported"]=="0"
            counts[period]["missing"]+=int(missing)
            counts[period]["missing_wet"]+=int(missing and y)
            old_scan=scan-5*MINUTE
            prev=past.get((period,old_scan.strftime("%Y%m%d%H%M")))
            if prev is None or prev["supported"]!="1":
                continue
            if old_scan+(10+h+5)*MINUTE!=target:
                raise ValueError("Mismatched exact-minute target")
            # The lag15 radar field is the calibrated-growth input at projection step four.
            if h==5:
                p=base([dict(horizon=10,growth=float(prev["lag15"]))],"finalist")[0]
                fresh=None if missing else float(r["p_growth5"])
                live=None
            else:
                if datetime.fromisoformat(prev["target15"])!=target or int(prev["y15"])!=y:
                    raise ValueError("Previous forecast label or timestamp differs")
                p=float(prev["p_growth15"])
                fresh=None if missing else base([dict(horizon=10,growth=float(r["lag15"]))],"finalist")[0]
                live=float(prev["p_live15"])
            rows.append(dict(period=period,target=target,wet=y,older=p,fresh=fresh,live=live,missing=missing))
        result=dict(climatology=climate,counts=counts)
        for label,missing in (("actual_archive_gaps",True),("withhold_an_available_latest_scan",False)):
            subset=[r for r in rows if r["missing"]==missing]
            result[label]={name:summarize([r for r in subset if name=="pooled" or r["period"]==name],climate,h)
                           for name in (*PERIODS,"pooled")}
        summary[h]=result
    (HERE/"stale-scan.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
