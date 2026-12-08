"""Retain an older complete gauge hour when the freshest minutes have not arrived."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"24-stations"))
import joint as j

DELAYS=(35,40,45,50,55,65)


def examples(year,delay):
    obs=j.n.coastal(year)
    # Keep the target clock fixed across delay scenarios.
    target=np.arange(150,len(obs),10)
    end=target-15-delay
    known=np.r_[0,np.cumsum(np.isfinite(obs))]
    count=np.r_[0,np.cumsum(obs>0)]
    ok=np.isfinite(obs[target])&(known[end+1]-known[end-59]==60)
    target,end=target[ok],end[ok]
    n=count[end+1]-count[end-59]
    last=np.maximum.accumulate(np.where(obs>0,np.arange(len(obs)),-9999))
    rec=np.where(n>0,np.exp(-(end-last[end])/15),0)
    x=np.column_stack((np.ones(len(end)),n>0,np.log1p(n),rec))
    origin=j.n.origin(year)
    d=[(origin+int(t)*j.n.MINUTE).astimezone(j.n.g.ZONE).date().toordinal() for t in target]
    return target,x,np.column_stack((d,obs[target]>0))


def main():
    models={}
    train=["2023","2024","2025"]
    for age in DELAYS:
        v=[examples(year,age) for year in train]
        x=np.vstack([item[1] for item in v]);y=np.concatenate([item[2][:,-1] for item in v])
        models[age]=dict(b=j.fit(x,y),rate=float(y.mean()))
    dump=json.dumps(models,indent=2)+"\n"
    lock=HERE/"stale-lock.json"
    if lock.exists() and lock.read_text()!=dump:
        raise ValueError("Training lock changed")
    lock.write_text(dump)
    out={}
    groups={age:[] for age in DELAYS}
    for year in ("2022","2022fall","2023fall","2026","2026fall"):
        vs={age:examples(year,age) for age in DELAYS}
        ids=vs[35][0]
        for target,_,_ in vs.values():
            ids=np.intersect1d(ids,target)
        out[year]={}
        for age,(target,x,rows) in vs.items():
            ix=np.searchsorted(target,ids)
            x=x[ix];rows=rows[ix]
            current=expit(x@models[age]["b"])
            unadjusted=expit(x@models[35]["b"])
            constant=np.full(len(x),models[35]["rate"])
            pair=(rows,current,unadjusted,constant)
            groups[age].append(pair)
            out[year][age]=j.n.compare([pair])
    out["pooled"]={age:j.n.compare(group) for age,group in groups.items()}
    (HERE/"stale-scores.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")

if __name__=="__main__":
    main()
