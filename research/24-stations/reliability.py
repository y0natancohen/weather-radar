"""Compare quoted probabilities and exact observed frequencies across the five calendars."""
import json
import numpy as np
from scipy.special import expit
import factors as f
import joint as j
import climate as c

def summarize(y,p):
    bands=[]
    for lo,hi in zip((0,.01,.03,.05,.1,.2),(.01,.03,.05,.1,.2,1.000001)):
        mask=(p>=lo)&(p<hi)
        if mask.any():bands.append(dict(min=lo,max=min(1.,hi),n=int(mask.sum()),wet=int(y[mask].sum()),p=float(p[mask].mean()),observed=float(y[mask].mean())))
    return dict(bands=bands,n=len(y),wet=int(y.sum()),p=float(p.mean()),observed=float(y.mean()),thresholds={str(t):dict(wet=int(y[p>=t].sum()),dry=int((1-y[p>=t]).sum())) for t in (.02,.05,.1)})
def run():
    m=json.loads((j.HERE/"joint-lock.json").read_text());s=json.loads((j.HERE/"climate-lock.json").read_text())
    rs={};parts=[]
    for year in f.YEARS:
        v=c.panel(year);l=v["x"][m["local"]]@m["coef"]+s["weight"]*c.cov(v,s["rate"],s["selected"])
        values=np.column_stack((v["rows"][:,-1],v["growth"],expit(l),expit(l+v["z"][m["region"]]@m["rcoef"])))
        def score(x):return {k:summarize(x[:,0],x[:,i]) for i,k in enumerate(("original","local_recent","regional_recent"),1)}
        rs[year]=score(values);parts.append(values)
    rs["pooled"]=score(np.vstack(parts))
    (j.HERE/"reliability.json").write_text(json.dumps(rs,indent=2,allow_nan=False)+"\n")
if __name__=="__main__":run()
