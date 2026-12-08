"""Compare radar probabilities when the exact wet target is the only tip in 21 minutes."""
import json
from pathlib import Path
import sys
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"25-onset"))
import minute_sensitivity as audit

def main():
    groups={}
    skipped=0
    for period in audit.PERIODS:
        rows,*_=audit.evaluate(period)
        obs=audit.station_archive(audit.PERIODS[period][2])
        prob=audit.g.base(rows,"finalist")
        for row,p in zip(rows,prob,strict=True):
            t=audit.g.issue_time(row["scan"])+15*audit.g.MINUTE
            values=[obs.get(t+i*audit.g.MINUTE) for i in range(-10,11)]
            if None in values:
                skipped+=1
                continue
            surrounding=(any(v>0 for v in values[:10]),any(v>0 for v in values[11:]))
            group={(False,False):"neither",(False,True):"after",(True,False):"before",(True,True):"both"}[surrounding]
            groups.setdefault(group,[]).append((p,int(values[10]>0),t.astimezone(audit.g.ZONE).date()))
    table={}
    for k,items in groups.items():
        p,y=np.array([(p,y) for p,y,_ in items]).T
        table[k]=dict(n=len(y),wet=int(y.sum()),wet_dates=len({d for _,y,d in items if y}),observed=float(y.mean()),
                     mean_probability=float(p.mean()),wet_mean_probability=float(p[y==1].mean()) if y.any() else None,
                     growth_brier=float(np.mean((p-y)**2)))
    out=dict(periods=list(audit.PERIODS),dropped_incomplete_21_min_from_three_min_support=skipped,strata=table)
    (HERE/"isolated.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    print(table)
if __name__=="__main__":main()
