"""Test an issue-time correction for changes in storm frequency across winters."""
from datetime import date
import json
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit,logit
import joint as j

HERE=j.HERE
ARMS=("fixed","day","three_days","week","slow_week")

def panel(year):
    out=j.panel(year);v=j.n.coastal(year)
    # Include each current target even if a long history is missing; zero adjustment then.
    targets=np.arange(110,len(v),10);e=targets-50;ok=np.r_[0,np.cumsum(np.isfinite(v))];w=np.r_[0,np.cumsum(v>0)]
    e=e[(ok[e+1]-ok[e-59]==60)&np.isfinite(v[targets])]
    if len(e)!=len(out["rows"]):raise ValueError("Different issue clock")
    right=e-59;fields={}
    for key,hours in (("day",24),("three_days",72),("week",168),("slow_week",168)):
        left=np.maximum(0,right-hours*60)
        n=ok[right]-ok[left];rain=w[right]-w[left];fields[key]=(n,rain,n>=max(.8*hours*60,60))
    out["previous"]=fields
    return out

def radarless_fit(parts,model):
    local=model["local"];region=model["region"]
    y=np.concatenate([v["rows"][:,-1] for v in parts])
    x=np.vstack([v["x"][local] for v in parts]);z=np.vstack([v["z"][region] for v in parts])
    b=j.fit(x,y);c=j.fit(z,y,expit(x@b))
    return b,c,float(y.mean())

def forecast(v,m,b,c):
    return expit(v["x"][m["local"]]@b+v["z"][m["region"]]@c)

def cov(v,rate,key):
    if key=="fixed":return np.zeros(len(v["rows"]))
    n,rain,use=v["previous"][key];prior=3*1440 if key=="slow_week" else 1440
    return np.where(use,np.log((rain+prior*rate)/(n+prior)/rate),0)

def fit(x,p,y):
    def obj(b):return np.mean((expit(logit(p)+x*b)-y)**2)+.00008*b*b
    o=minimize_scalar(obj,bounds=(0,1),method="bounded")
    if not o.success:raise ValueError(o.message)
    return o.x

def freeze(base,parts):
    val={k:[] for k in ARMS}
    for k,v in parts.items():
        t=[p for n,p in parts.items() if n!=k];b,c,rate=radarless_fit(t,base)
        y=np.concatenate([s["rows"][:,-1] for s in t]);p=np.concatenate([forecast(s,base,b,c) for s in t])
        for arm in ARMS:
            weight=fit(np.concatenate([cov(s,rate,arm) for s in t]),p,y) if arm!="fixed" else 0.
            q=expit(logit(forecast(v,base,b,c))+weight*cov(v,rate,arm));val[arm].append(float(((q-v["rows"][:,-1])**2).mean()))
    selected=min(val,key=lambda k:np.mean(val[k]))
    t=list(parts.values());b,c,rate=radarless_fit(t,base)
    np.testing.assert_allclose(b,base["coef"],atol=1e-9)
    beta=fit(np.concatenate([cov(s,rate,selected) for s in t]),np.concatenate([forecast(s,base,b,c) for s in t]),
             np.concatenate([s["rows"][:,-1] for s in t])) if selected!="fixed" else 0.
    return dict(selected=selected,weight=beta,cv=val,rate=rate)

def run(years):
    base=json.loads((HERE/"joint-lock.json").read_text())
    dest=HERE/"climate-lock.json"
    if dest.exists():m=json.loads(dest.read_text())
    else:
        m=freeze(base,{k:panel(k) for k in j.TRAIN});dest.write_text(json.dumps(m,indent=2)+"\n")
    groups=[];rs={}
    for year in years:
        v=panel(year);p=forecast(v,base,base["coef"],base["rcoef"])
        q=expit(logit(p)+m["weight"]*cov(v,m["rate"],m["selected"]))
        g=(v["rows"],q,p,v["growth"]);groups.append(g);rs[year]=j.n.compare([g])
    rs["pooled"]=j.n.compare(groups)
    (HERE/"climate-scores.json").write_text(json.dumps(rs,indent=2,allow_nan=False)+"\n")

if __name__=="__main__":
    import sys
    run(sys.argv[1:] or ("2022","2026"))
