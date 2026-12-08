"""Replay the freshest complete radar quartet at increasing age limits during archive gaps."""
import json
import sys
from pathlib import Path
import numpy as np
from scipy.special import expit

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"28-weak"))
import stale_radar as s

AGES=(15,20,25,30,40,55)
PROJECTIONS=(25,35,40,65,70)

def collect(period):
    lo,hi,archive,folder=s.PERIODS[period]
    obs=s.station_archive(archive)
    raw=[r for r in s.read(s.R/"21-long"/f"{period}-raw.csv.gz") if r["horizon"]=="30"]
    clock=raw if period=="february" else s.read(s.R/folder/"predictions.csv.gz")
    states={s.g.issue_time(r["scan"]):r["supported"]=="1" for r in clock}
    fields={s.g.issue_time(r["scan"]):[float(r[f"growth{k}"]) for k in PROJECTIONS] for r in raw if r.get("supported","1")=="1"}
    if len(states)!=len(clock):raise ValueError("Duplicate issue clock")
    prior=float(expit(s.CLIMATE["maps"]["10/15"]["beta"][0]))
    gaps=[];control=[]
    def forecast(issue,t,age):
        historical=issue-(age-10)*s.g.MINUTE
        if not states.get(historical,False) or historical not in fields:return None
        x=float(np.interp(age+15,PROJECTIONS,fields[historical]))
        p=float(s.g.base([dict(horizon=15,growth=x)],"finalist")[0])
        y=int(obs[t]>0)
        return dict(age=age,wet=y,day=t.astimezone(s.g.ZONE).date().toordinal(),target=t.isoformat(),prior=prior,
                    probability=p,old_loss=(p-y)**2,prior_loss=(prior-y)**2)
    for issue,supported in sorted(states.items()):
        t=issue+15*s.g.MINUTE
        if t not in obs or not lo<=t.astimezone(s.g.ZONE).date().isoformat()<hi:continue
        if supported:
            group=[forecast(issue,t,age) for age in (10,*AGES)]
            if all(row is not None for row in group):control.append(group)
        else:
            chosen=None
            for age in range(15,56,5):
                chosen=forecast(issue,t,age)
                if chosen is not None:break
            gaps.append(dict(target=t.isoformat(),wet=int(obs[t]>0),chosen=chosen))
    return gaps,control

def main():
    panels={p:collect(p) for p in s.PERIODS}
    gaps=[r for rows,_ in panels.values() for r in rows]
    out=dict(gaps=len(gaps),gap_wet=sum(r["wet"] for r in gaps),coverage={},same_targets={},
             gap_wet_cases=[r for r in gaps if r["wet"]])
    for age in AGES:
        groups=[[r["chosen"] for r in rows if r["chosen"] is not None and r["chosen"]["age"]<=age] for rows,_ in panels.values()]
        out["coverage"][age]=s.summarize(groups)
    for i,age in enumerate((10,*AGES)):
        groups=[[q[i] for q in rows] for _,rows in panels.values()]
        fresh=[[dict(q[i],prior=q[0]["probability"],prior_loss=q[0]["old_loss"]) for q in rows] for _,rows in panels.values()]
        out["same_targets"][age]=dict(vs_constant=s.summarize(groups),vs_fresh=s.summarize(fresh))
    (HERE/"age.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    for age,v in out["coverage"].items():print(age,v["n"],v["wet"],v["skill"])
    for age,r in out["same_targets"].items():print(age,r["vs_fresh"]["n"],r["vs_fresh"]["wet"],r["vs_fresh"]["skill"],r["vs_constant"]["skill"])

if __name__=="__main__":main()
