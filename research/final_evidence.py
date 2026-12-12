"""Summarize the final matched comparison, resampling whole weather blocks."""
import json

import numpy as np
from combined_growth import OUT
from prepare import ROOT
from study import clean


def uncertainty(days, draws):
    result = []
    for indexes in draws:
        block = days[:,indexes].sum(axis=1)
        hits, union = block[:,:,:2,0], block[:,:,:2,1]
        csi = np.divide(hits,union,out=np.full(hits.shape,np.nan),where=union>0)
        weighted = .6*csi[:,:,0]+.4*csi[:,:,1]
        result.append(weighted[1]-weighted[0])
    return np.nanquantile(result,[.025,.975],axis=0).T.tolist()


def summarize(arms):
    rows = list(arms.values())
    days = np.array([row["days"] for row in rows])
    count = days.shape[1]//2
    rng = np.random.default_rng(42)
    block = 2*rng.integers(count,size=(2000,count))
    draws = np.stack([block,block+1],axis=-1).reshape(2000,-1)
    intervals = uncertainty(days,draws)
    cases = []
    for i, minutes in enumerate((5,10,15,30,60)):
        totals = days[:,:,i].sum(axis=1)
        stats = []
        for model in totals:
            zones = []
            for hits, union, wet, _, _ in model:
                zones.append(dict(hits=int(hits),misses=int(wet-hits),false_alerts=int(union-wet)))
            stats.append(zones)
        cases.append(dict(minutes=minutes, weighted=[r["metrics"]["weighted"][i] for r in rows],
                          central=[r["metrics"]["central"][i] for r in rows],home=[r["metrics"]["home"][i] for r in rows],
                          two_day_interval=intervals[i] if intervals else None,errors=stats))
    return cases


if __name__ == "__main__":
    output = {stage:summarize(json.loads((OUT/(stage+".json")).read_text())) for stage in ("selection","confirmation")}
    dest = ROOT.parent / "experiments_log/04-final/metrics.json"
    dest.write_text(json.dumps(clean(output),indent=2,allow_nan=False))
