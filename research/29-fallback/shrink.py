"""Fit age-dependent shrinkage of stale radar on the original development calendars."""
import csv
import gzip
import json
from pathlib import Path

import numpy as np
from scipy.optimize import isotonic_regression
import age as a

s=a.s
AGES=np.asarray(a.AGES)
PRIOR=float(a.expit(s.CLIMATE["maps"]["10/15"]["beta"][0]))

def develop(split,obs):
    src=s.R/"07-point"
    weights=json.loads((src/f"{split}-design.json").read_bytes())["weights"]
    fields={}
    with gzip.open(src/f"{split}-features.csv.gz","rt") as f:
        for r in csv.DictReader(f):
            lead=int(r["scan_lead"])
            if lead in a.PROJECTIONS:
                fields.setdefault(r["scan"],{})[lead]=float(r["growth"])
    end=max(fields)[:8]
    rows=[]
    for stamp,leads in fields.items():
        if set(leads)!=set(a.PROJECTIONS):raise ValueError("Missing forecast projection")
        scan=s.g.issue_time(stamp)-10*s.g.MINUTE
        for age in AGES:
            t=scan+(int(age)+15)*s.g.MINUTE
            if t not in obs or t.astimezone(s.g.ZONE).strftime("%Y%m%d")>end:continue
            x=np.interp(age+15,a.PROJECTIONS,[leads[k] for k in a.PROJECTIONS])
            p=s.g.base([dict(growth=x,horizon=15)],"finalist")[0]
            rows.append([age,p,int(obs[t]>0),weights[stamp]])
    return np.array(rows)

def coef(rows):
    w=rows[:,3];delta=rows[:,1]-PRIOR
    return float(np.clip(np.sum(w*delta*(rows[:,2]-PRIOR))/np.sum(w*delta**2),0,1))

def train(rows):
    ind=[coef(rows[rows[:,0]==age]) for age in AGES]
    return dict(raw=np.ones(len(AGES)).tolist(),shared=np.repeat(coef(rows),len(AGES)).tolist(),
                independent=ind,monotone=isotonic_regression(ind,increasing=False).x.tolist())

def apply(rows,params):
    b=np.array(params)[np.searchsorted(AGES,rows[:,0])]
    return PRIOR+b*(rows[:,1]-PRIOR)

def main():
    obs=s.g.load_minutes(s.R/"07-point/cache/gauge")
    old,new=[develop(split,obs) for split in ("train_old","train")]
    trial=train(old)
    loss={k:float(np.average((apply(new,b)-new[:,2])**2,weights=new[:,3])) for k,b in trial.items()}
    choice=min(loss,key=loss.__getitem__)
    fitted=train(np.vstack((old,new)))[choice]
    lock=dict(ages=AGES.tolist(),choice=choice,weights=fitted,dev=loss,n_old=len(old),n_new=len(new))
    loc=a.HERE/"shrink-lock.json"
    raw=json.dumps(lock,indent=2)+"\n"
    if loc.exists() and raw!=loc.read_text():raise ValueError("Previous frozen model differs")
    loc.write_text(raw)
    panels={p:a.collect(p) for p in s.PERIODS}
    def score(groups,index):
        adjusted=[];original=[]
        for cases in groups:
            adj=[];orig=[]
            for r in cases:
                q=PRIOR+fitted[index]*(r["probability"]-PRIOR)
                adj.append(dict(r,probability=q,old_loss=(q-r["wet"])**2))
                orig.append(dict(adj[-1],prior=r["probability"],prior_loss=r["old_loss"]))
            adjusted.append(adj);original.append(orig)
        return dict(vs_constant=s.summarize(adjusted),vs_raw=s.summarize(original))
    result={}
    for i,age in enumerate(AGES):
        groups=[[grp[i+1] for grp in rows] for _,rows in panels.values()]
        result[str(age)]=score(groups,i)
    (a.HERE/"shrink-scores.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(lock)
    for k,v in result.items():print(k,v["vs_raw"]["skill"],v["vs_raw"]["skill_ci"])
if __name__=="__main__":main()
