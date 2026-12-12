"""Recover a zero only when independent precipitation totals leave no unaccounted rain."""
from datetime import datetime,timezone,timedelta
import gzip,json
import numpy as np
from gauge_backup import g


def reconstruct(start,minutes,obs,folder):
    totals={}
    for file in sorted(folder.glob("*.gz")):
        for row in json.load(gzip.open(file))["data"]["records"]:
            if row["sid"]!="178":raise ValueError("Wrong totals channel")
            t=datetime.strptime(row["date_for_sort"],"%Y%m%d%H%M").replace(tzinfo=timezone(timedelta(hours=2)))
            if t in totals and totals[t]!=row["Rain"]:raise ValueError("Conflicting totals")
            totals[t]=row["Rain"]
    recovered=dict(obs); stats=dict(matched_dry=0,matched_wet=0,missing=0,mismatch=0,imputed_zero=0)
    for i in range(10,minutes+1,10):
        end=start+i*g.MINUTE
        v=totals.get(end)
        if v in (None,"-"):
            stats["missing"]+=1;continue
        mm=float(v)
        if not np.isfinite(mm) or mm<0:raise ValueError("Invalid total")
        times=[end-j*g.MINUTE for j in range(10)]
        known=[obs[t] for t in times if t in obs]
        if abs(sum(known)-mm)>1e-6:
            stats["mismatch"]+=1;continue
        stats["matched_wet" if mm else "matched_dry"]+=1
        for t in times:
            if t not in recovered:
                recovered[t]=0.;stats["imputed_zero"]+=1
    return recovered,stats
