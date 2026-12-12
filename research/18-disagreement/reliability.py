"""Quantify calibration uncertainty at the probabilities displayed to a coastal user."""
from datetime import date, datetime
import csv
import gzip
import json
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"16-forward"))
import mixture

G=mixture.G
EDGES=(0,.01,.05,.2,.4,.6,.8,1.)
PERIODS={"winter":("2025-01-05","2025-03-02"),"january":("2026-01-19","2026-02-01"),"march":("2026-03-01","2026-03-16")}


def summarize(parts,lo,hi):
    blocks=[]
    days=set()
    for name,(dates,y,p) in parts.items():
        start,end=map(date.fromisoformat,PERIODS[name])
        indices=np.array([(d-start).days//2 for d in dates])
        use=(p>=lo)&(p<hi)
        totals=np.zeros((((end-start).days+1)//2,4))
        np.add.at(totals,indices[use],np.column_stack((np.ones(sum(use)),y[use],p[use],(p[use]-y[use])**2)))
        blocks.append(totals)
        days.update(dates[i] for i in np.flatnonzero(use))
    n,wet,probs,loss=sum(b.sum(axis=0) for b in blocks)
    if not n:
        return dict(n=0)
    rng=np.random.default_rng(1821)
    draws=sum(b[rng.integers(len(b),size=(5000,len(b)))].sum(axis=1) for b in blocks)
    valid=draws[draws[:,0]>0]
    rate=valid[:,1]/valid[:,0]
    diff=(valid[:,2]-valid[:,1])/valid[:,0]
    return dict(n=int(n),wet=int(wet),dates=len(days),mean_probability=probs/n,
                observed=wet/n,brier=loss/n,observed_ci=np.quantile(rate,[.025,.975]).tolist(),
                overprediction_ci=np.quantile(diff,[.025,.975]).tolist(),
                represented_draws=len(valid),total_draws=len(draws))


def main():
    obs=G.load_minutes(cache=HERE.parent/"13-winter/cache/gauge")
    rows=mixture.winter_rows(15,obs)
    lock=json.loads((HERE.parent/"14-dense/lock.json").read_text())
    growth,live,chall,_,_=mixture.prediction_inputs(rows,obs,lock)
    models=("growth","live","challenger")
    weather={"winter":([ (G.issue_time(r["scan"])+15*G.MINUTE).astimezone(G.ZONE).date() for r in rows],
                        np.array([r["y"] for r in rows]),dict(zip(models,[growth,live,chall],strict=True)))}
    with gzip.open(HERE.parent/"16-forward/predictions.csv.gz","rt") as stream:
        records=[r for r in csv.DictReader(stream) if r["supported"]=="1" and r["eligible15"]=="1" and r["y15"]!=""]
    for name in ("january","march"):
        group=[r for r in records if r["period"]==name]
        weather[name]=([datetime.fromisoformat(r["target15"]).date() for r in group],np.array([int(r["y15"]) for r in group]),
                       {k:np.array([float(r["p_"+k+"15"]) for r in group]) for k in models})
    output={}
    for key in [*weather,"pooled"]:
        output[key]={}
        for model in models:
            subsets={name:(dates,y,p[model]) for name,(dates,y,p) in weather.items() if name==key or key=="pooled"}
            bins={f"{lo:g}-{hi:g}":summarize(subsets,lo,hi) for lo,hi in zip(EDGES,EDGES[1:])}
            if sum(r["n"] for r in bins.values()) != sum(len(v[0]) for v in subsets.values()):
                raise ValueError("Unaccounted forecast")
            output[key][model]=bins
    (HERE/"reliability.json").write_text(json.dumps(output,indent=2,allow_nan=False)+"\n")

if __name__=="__main__":
    main()
