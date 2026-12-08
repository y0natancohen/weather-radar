"""Separate gauge verification by issue-time wet history and retrospective first arrivals."""
from datetime import date
import json
import numpy as np
from elapsed import HERE,data,samples,prediction

def run():
    lock=json.loads((HERE/"elapsed-lock.json").read_text())["50"]
    rows=samples(data("2024"),50,5)
    p=prediction(rows[:,1],rows[:,2],lock);y=rows[:,-1]
    out={}
    for name,keep in (("dry_history",rows[:,2]==0),("one_wet_minute",rows[:,2]==1),("multiple_wet_minutes",rows[:,2]>=2)):
        q=p[keep]; wet=y[keep]; loss=(q-wet)**2
        out[name]=dict(n=len(q),wet=int(wet.sum()),observed=float(wet.mean()),predicted=float(q.mean()),brier=float(loss.mean()),nll=float(-np.log(np.where(wet,q,1-q)).mean()))
    best=float(y.mean()*(1-y.mean()))
    out["test_prevalence_constant_diagnostic"]=dict(p=float(y.mean()),brier=best,skill=1-float(((p-y)**2).mean())/best)
    (HERE/"regimes.json").write_text(json.dumps(out,indent=2)+"\n")
if __name__=="__main__":run()
