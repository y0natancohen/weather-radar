"""Replay frozen coastal forecasts on every locally recoverable February origin."""
from concurrent.futures import ProcessPoolExecutor
from datetime import timedelta
import json
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"16-forward"))
import forecast
import mixture
from census_plan import BEGIN, END, LEADS, MIN, R, cache_inventory, rows, stamp

def project(paths):
    return forecast.winter.point(paths)[3:]


def main():
    for p,sha in forecast.LOCKS.items():
        if forecast.digest(p)!=sha:raise ValueError("Changed frozen model")
    obs=mixture.G.load_minutes(R/"07-point/cache/gauge")
    weights=json.loads((R/"07-point/february-design.json").read_text())["weights"]
    orig={r["scan"]:float(r["p"]) for r in rows(R/"07-point/predictions.csv.gz") if r["age"]=="10" and r["horizon"]=="15" and r["split"]=="february" and r["model"]=="finalist"}
    stamps={}
    t=BEGIN+15*MIN
    while t+max(LEADS)*MIN<END:
        if all(t+k*MIN in obs for k in LEADS):
            stamps[stamp(t)]=tuple(stamp(t-j*MIN) for j in (15,10,5,0))
        t+=5*MIN
    _,_,paths=cache_inventory({s for seq in stamps.values() for s in seq})
    keys=[k for k,seq in stamps.items() if all(s in paths for s in seq)]
    with ProcessPoolExecutor(4,initializer=forecast.single_thread) as pool:
        values=list(pool.map(project,[tuple(paths[s] for s in stamps[k]) for k in keys],chunksize=32))
    records=[]
    for k,(live,growth,lag5) in zip(keys,values,strict=True):
        target=mixture.G.issue_time(k)+15*MIN
        records.append(dict(scan=k,horizon=15,w=1,y=int(obs[target]>0),live=live,growth=growth,lag5=lag5))
    params=json.loads((R/"14-dense/lock.json").read_text())
    p,live,q,_,_=mixture.prediction_inputs(records,obs,params)
    selected=np.array([k in orig for k in keys])
    np.testing.assert_allclose(p[selected],[orig[k] for k in keys if k in orig],rtol=1e-5,atol=2e-7)
    if not set(orig)<=set(keys):raise ValueError("Missing original support")
    y=np.array([r["y"] for r in records])
    out={}
    for name,take,weighted in (("original_weighted",selected,True),("original_unweighted",selected,False),
                               ("additional",~selected,False),("all_local",np.ones(len(y),bool),False)):
        w=np.array([weights[k] if weighted else 1 for k,keep in zip(keys,take) if keep])
        truth=y[take]
        summary=dict(n=len(truth),wet=int(truth.sum()),weight=int(w.sum()),wet_rate=float(np.average(truth,weights=w)))
        for model,v in (("growth",p),("live",live),("weather_block",q)):
            pred=v[take]
            summary[model]=dict(brier=float(np.average((pred-truth)**2,weights=w)),nll=float(np.average(-np.log(np.where(truth,pred,1-pred)),weights=w)),
                                mean_probability=float(np.average(pred,weights=w)),max_probability=float(pred.max()))
        summary["skill_vs_growth"]=1-summary["weather_block"]["brier"]/summary["growth"]["brier"]
        out[name]=summary
    (HERE/"census-local.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    print(out)

if __name__=="__main__":
    main()
