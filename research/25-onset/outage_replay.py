"""Refit both backup strategies before replaying winter 2025 archived radar gaps."""
import csv
import gzip
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"24-stations"))
import climate as c
import elapsed
j=c.j


def main():
    train={y:c.panel(y) for y in ("2023","2024")}
    m=j.train(train)
    cl=c.freeze(m,train)
    rows=np.vstack([v["rows"] for v in train.values()])
    control=dict(family="wet_hour",coef=elapsed.fit(rows,"wet_hour"))
    lock=dict(training=list(train),joint=m,climate=cl,control=control)
    dest=HERE/"outage-lock.json"
    raw=json.dumps(lock,indent=2)+"\n"
    if dest.exists() and dest.read_text()!=raw:
        raise ValueError("Fitted coefficients differ from stored lock")
    dest.write_text(raw)

    v=c.panel("2025")
    coast=j.n.coastal("2025")
    origin=j.n.origin("2025")
    ids=np.arange(110,len(coast),10)
    valid=np.r_[0,np.cumsum(np.isfinite(coast))]
    ids=ids[(valid[ids-49]-valid[ids-109]==60)&np.isfinite(coast[ids])]
    targets={origin+int(i)*j.n.MINUTE:k for k,i in enumerate(ids)}
    y=v["rows"][:,-1]
    np.testing.assert_array_equal(y,coast[ids]>0)
    z=v["x"][m["local"]]@m["coef"]+cl["weight"]*c.cov(v,cl["rate"],cl["selected"])
    local=expit(z)
    regional=expit(z+v["z"][m["region"]]@m["rcoef"])
    old=elapsed.prediction(v["rows"][:,1],v["rows"][:,2],control)
    seen=set()
    selected=[]
    with gzip.open(HERE.parent/"15-census/predictions.csv.gz","rt") as f:
        for r in csv.DictReader(f):
            target=j.n.g.issue_time(r["scan"])+15*j.n.MINUTE
            if target not in targets:
                continue
            if target in seen:
                raise ValueError("Duplicate radar origin")
            seen.add(target)
            if r["supported"]=="0":
                selected.append(targets[target])
    mask=np.asarray(selected,dtype=int)
    result={}
    for key,q in (("local",local),("regional",regional)):
        result[key]=j.n.compare([(v["rows"][mask],q[mask],old[mask],np.full(len(mask),rows[:,-1].mean()))])
    times=list(targets)
    result["wet_cases"]=[dict(target=times[i].isoformat(),old=float(old[i]),local=float(local[i]),regional=float(regional[i])) for i in mask if y[i]]
    result["clock"]=dict(complete_gauge=len(targets),joined=len(seen),outages=len(mask))
    (HERE/"outage-scores.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")

if __name__=="__main__":
    main()
