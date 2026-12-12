"""Decompose the frozen +15 Brier comparison across observed gauge rain episodes."""
import csv
from datetime import datetime, timedelta
import gzip
import json
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"16-forward"))
import mixture
G=mixture.G
BOUNDS={"winter":("2025-01-05","2025-03-02"),"january":("2026-01-19","2026-02-01"),"march":("2026-03-01","2026-03-16")}
HOUR=timedelta(hours=1)


def evaluate(name,obs,dates,y,growth,chall,gap):
    lo,hi=[datetime.fromisoformat(t).replace(tzinfo=G.ZONE) for t in BOUNDS[name]]
    wet=sorted(t for t,v in obs.items() if lo<=t<hi and v>0)
    spans=[]
    for t in wet:
        if not spans or t-spans[-1][1]>gap*HOUR:
            spans.append([t,t])
        else:
            spans[-1][1]=t
    dates=np.array(dates)
    groups=np.full(len(y),-1)
    episodes=[]
    l0=(growth-y)**2; l1=(chall-y)**2
    def scores(idx):
        if not np.any(idx):
            return dict(n=0)
        return dict(n=int(idx.sum()),wet=int(y[idx].sum()),sum_growth=float(l0[idx].sum()),
                    sum_challenger=float(l1[idx].sum()),gain_sum=float((l0[idx]-l1[idx]).sum()))
    for i,(start,end) in enumerate(spans):
        include=(dates>=start-HOUR)&(dates<=end+HOUR)
        if np.any(groups[include]!=-1):
            raise ValueError("Overlapping episode shoulders")
        groups[include]=i
        left=max(lo,start-HOUR); right=min(hi-G.MINUTE,end+HOUR)
        known=sum((left+j*G.MINUTE) in obs for j in range(int((right-left)/G.MINUTE)+1))
        episodes.append(dict(start=start.astimezone(G.ZONE).isoformat(),end=end.astimezone(G.ZONE).isoformat(),
            known_minutes=known,minutes=int((right-left)/G.MINUTE)+1,**scores(include)))
    keep=[e for e in episodes if e["n"] and e["wet"]]
    total=(l0-l1).sum()
    influences=[dict(start=e["start"],remaining_gain=float(total-e["gain_sum"])) for e in episodes if e["n"]]
    return dict(episode_count=len(spans),eligible_rain_episodes=len(keep),wins=sum(e["gain_sum"]>0 for e in keep),
        losses=sum(e["gain_sum"]<0 for e in keep),total=scores(np.ones(len(y),bool)),outside=scores(groups==-1),
        within=scores(groups>=0),sign_reversals=sum(bool(x["remaining_gain"]*total<0) for x in influences),
        episodes=episodes)


def main():
    obs=G.load_minutes(cache=HERE.parent/"13-winter/cache/gauge")
    rows=mixture.winter_rows(15,obs)
    lock=json.loads((HERE.parent/"14-dense/lock.json").read_text())
    growth,_,p,_,_=mixture.prediction_inputs(rows,obs,lock)
    inputs={"winter":(obs,[G.issue_time(r["scan"])+15*G.MINUTE for r in rows],np.array([r["y"] for r in rows]),growth,p)}
    forward=HERE.parent/"16-forward"; obs=G.load_minutes(cache=forward/"cache/gauge")
    with gzip.open(forward/"predictions.csv.gz","rt") as stream:
        rows=[r for r in csv.DictReader(stream) if r["supported"]=="1" and r["eligible15"]=="1" and r["y15"]!=""]
    for period in ("january","march"):
        records=[r for r in rows if r["period"]==period]
        inputs[period]=(obs,[datetime.fromisoformat(r["target15"]) for r in records],np.array([int(r["y15"]) for r in records]),
            np.array([float(r["p_growth15"]) for r in records]),np.array([float(r["p_challenger15"]) for r in records]))
    out={str(gap):{period:evaluate(period,*args,gap) for period,args in inputs.items()} for gap in (3,6,12)}
    (HERE/"episodes.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    for name,v in out["6"].items():
        print(name,{k:v[k] for k in ("episode_count","eligible_rain_episodes","wins","losses","sign_reversals","within","outside")})

if __name__=="__main__":
    main()
