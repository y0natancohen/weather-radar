"""Replay frozen probabilities under the empirical gauge freshness of nine night-time requests."""
from collections import Counter
import csv
from datetime import datetime
import gzip
import json
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"16-forward"))
import mixture

g=mixture.G
storm=mixture.storm
LAST="20261208T021359"


def receipt_scenarios():
    scenarios=Counter()
    for path in sorted((HERE.parent/"11-gauge/receipts").glob("*.json")):
        if path.stem>LAST:
            continue
        rec=json.loads(path.read_text())
        minute=datetime.fromisoformat(rec["requested_at"]).replace(second=0,microsecond=0)
        lag=int((minute-datetime.fromisoformat(rec["latest"]))/g.MINUTE)
        if not rec["complete_history"]["40"]["120"]:
            raise ValueError(f"Cannot assume contiguous older history for {path}")
        strict=rec["complete_history"]["20"]["60"]
        scenarios[(strict,max(20,lag))]+=1
    return scenarios


def panel(rows,obs,lock,scenarios):
    y=np.array([r["y"] for r in rows]); w=np.array([r["w"] for r in rows])
    h,={r["horizon"] for r in rows}
    dates=[(g.issue_time(r["scan"])+h*g.MINUTE).astimezone(g.ZONE).date() for r in rows]
    blocks=np.array([(d-min(dates)).days//2 for d in dates])
    growth=g.base(rows,"finalist"); live=g.base(rows,"reference")
    departures=json.loads((HERE.parent/"12-departure/lock.json").read_text())
    def forecast(delay):
        x,_=storm.dep.matrix(rows,obs if delay is not None else {},delay or 20)
        if h==5:
            return storm.dep.forecast(x,rows,departures["models"][departures["winner"]],departures["winner"])
        q=storm.dep.forecast(x,rows,lock["raw_params"],storm.bounded.FAMILY)
        return storm.predict(lock["winner"],lock["beta"][str(h)],growth,q)
    p={d:forecast(d) for d in {None,20,*[d for _,d in scenarios]}}
    policies={"complete_archive":{20:1}, "strict_cutoff":Counter(),"stale_history":Counter()}
    for (complete,d),count in scenarios.items():
        policies["strict_cutoff"][20 if complete else None]+=count
        policies["stale_history"][d]+=count
    out={}
    for name,weights in policies.items():
        def expectation(fn):
            return sum(count*fn(p[d]) for d,count in weights.items())/sum(weights.values())
        loss=expectation(lambda v:(v-y)**2)
        sums=np.column_stack([w,w*(growth-y)**2,w*(live-y)**2,w*loss])
        gains=g.gain_intervals([np.stack([sums[blocks==i].sum(axis=0) for i in range(max(blocks)+1)])])
        out[name]=dict(n=len(y),wet=int(y.sum()),wet_dates=len({d for d,v in zip(dates,y) if v}),
                       brier=float(np.average(loss,weights=w)),mean_probability=float(np.average(expectation(lambda v:v),weights=w)),
                       nll=float(np.average(expectation(lambda v:-np.log(np.where(y,v,1-v))),weights=w)),
                       wet_loss=float(np.average(loss*y,weights=w)),dry_loss=float(np.average(loss*(1-y),weights=w)),
                       gain_vs_growth=gains["reference"],gain_vs_live=gains["climatology"])
    return out


if __name__=="__main__":
    scenarios=receipt_scenarios()
    obs=g.load_minutes(HERE.parent/"07-point/cache/gauge")
    lock=json.loads((HERE.parent/"14-dense/lock.json").read_text())
    rows=g.load("selection")
    out={"receipts":[dict(history_at_20m=state,assumed_delay_min=d,count=n) for (state,d),n in sorted(scenarios.items())],
         "selection":{h:panel([r for r in rows if r["horizon"]==h],obs,lock,scenarios) for h in g.LEADS}}
    winter=g.load_minutes(cache=HERE.parent/"13-winter/cache/gauge")
    out["winter"]={h:panel(mixture.winter_rows(h,winter),winter,lock,scenarios) for h in (5,15)}
    forward=HERE.parent/"16-forward"
    forward_obs=g.load_minutes(cache=forward/"cache/gauge")
    with gzip.open(forward/"predictions.csv.gz","rt") as stream:
        scans=[r for r in csv.DictReader(stream) if r["supported"]=="1"]
    out["forward"]={}
    for period in ("january","march"):
        out["forward"][period]={}
        for h in (5,15):
            rows=[dict(scan=r["scan"],horizon=h,w=1,y=int(r[f"y{h}"]),growth=float(r[f"growth{h}"]),
                       live=float(r[f"live{h}"]),lag5=float(r[f"lag{h}"]))
                  for r in scans if r["period"]==period and r[f"eligible{h}"]=="1" and r[f"y{h}"]!=""]
            out["forward"][period][h]=panel(rows,forward_obs,lock,scenarios)
    (HERE/"latency.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
