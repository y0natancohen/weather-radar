"""Train a gauge backup using every minute and the actual age of the latest observation."""
from datetime import datetime,timedelta
import json
from pathlib import Path
import numpy as np
from scipy.special import expit,logit
from scipy.optimize import minimize

from gauge_backup import HERE,R,g,LEADS,forecast as old_forecast,clock

DELAYS=(20,35,50)
ARMS=("constant","wet_hour","recency","recency_and_rate")
DATES={"2025":("2025-01-05","2025-03-02"),"2024":("2024-01-01","2024-02-26")}

def data(year):
    folder=R/"13-winter/cache/gauge" if year=="2025" else HERE/"work/2024/cache/gauge"
    obs=g.load_minutes(cache=folder)
    lo,hi=[datetime.fromisoformat(t).replace(tzinfo=g.ZONE) for t in DATES[year]]
    values=np.array([obs.get(lo+g.MINUTE*i,np.nan) for i in range((hi-lo).days*1440)])
    idx=np.arange(len(values));wet=(values>0).astype(int);ok=np.isfinite(values)
    def window(a):
        sums=np.r_[0,np.cumsum(a)]
        return sums[idx+1]-sums[np.maximum(idx-59,0)]
    count=window(wet);known=window(ok)==60
    gap=np.minimum(60,idx-np.maximum.accumulate(np.where(wet,idx,-9999)))
    return values,known,gap,count

def design(gap,n,arm):
    cols=[np.ones(len(n))]
    if arm!="constant":cols.append((n>0).astype(float))
    if arm.startswith("recency"):cols.append(np.exp(-gap/10)*(n>0))
    if arm=="recency_and_rate":cols.append(np.log1p(n)/2)
    return np.column_stack(cols)

def samples(dataset,lookahead,step):
    values,known,gap,count=dataset
    end=np.arange(60,len(values)-lookahead)
    end=end[(end+lookahead)%step==0]
    target=end+lookahead
    use=known[end]&np.isfinite(values[target])
    return np.column_stack((target[use]//1440,gap[end[use]],count[end[use]],(values[target[use]]>0).astype(int)))

def fit(rows,family):
    # Sufficient statistics permit exact minute-level fitting without repeated rows.
    features=design(rows[:,1],rows[:,2],family)
    x,idx=np.unique(features,axis=0,return_inverse=True)
    n=np.bincount(idx); wet=np.bincount(idx,weights=rows[:,3])
    def loss(b):
        z=x@b;p=expit(z);penalty=b.copy();penalty[0]=0
        return ((n@np.logaddexp(0,z)-wet@z)/len(rows)+.0003*(penalty@penalty),
                x.T@(n*p-wet)/len(rows)+.0006*penalty)
    opt=minimize(loss,[logit((wet.sum()+.5)/(len(rows)+1)),*([0.]*(x.shape[1]-1))],jac=True,method="L-BFGS-B",options={"gtol":1e-8})
    if not opt.success:raise ValueError(opt.message)
    return opt.x.tolist()

def prediction(gap,count,m):
    return expit(design(gap,count,m["family"])@m["coef"])

def train():
    d=data("2025");models={}
    for ahead in sorted({h+lag for h in LEADS for lag in DELAYS}):
        rows=samples(d,ahead,1)
        cv={}
        for fam in ARMS:
            q=np.full(len(rows),np.nan)
            for start in range(0,56,14):
                t=rows[:,0];a=(t<start-1)|(t>=start+15);b=(t>=start)&(t<start+14)
                q[b]=prediction(rows[b,1],rows[b,2],dict(family=fam,coef=fit(rows[a],fam)))
            if not np.isfinite(q).all():raise ValueError("Incomplete CV")
            cv[fam]=float(np.mean((q-rows[:,3])**2))
        family=min(cv,key=cv.__getitem__)
        models[str(ahead)]=dict(family=family,coef=fit(rows,family),cv=cv,n=len(rows))
    return models

def compare(parts):
    panels=[];collect=[]
    for rows,q,old,base in parts:
        y=rows[:,-1];d=rows[:,0].astype(int);probs=np.column_stack((old,base,q))
        b=np.zeros(((d.max()-d.min())//2+1,4));loss=(probs-y[:,None])**2
        np.add.at(b,(d-d.min())//2,np.column_stack((np.ones(len(y)),loss)))
        panels.append(b);collect.append(np.column_stack((d,y,probs)))
    a=np.vstack(collect);y=a[:,1];out={}
    for key,p in zip(("previous","constant","elapsed"),a[:,2:].T,strict=True):
        loss=(p-y)**2
        out[key]=dict(brier=float(loss.mean()),nll=float(-np.log(np.where(y,p,1-p)).mean()),mean=float(p.mean()),wet=float((loss*y).mean()),dry=float((loss*(1-y)).mean()))
    gain=g.gain_intervals(panels)
    return dict(n=len(y),wet=int(y.sum()),wet_dates=len(set(a[y==1,0])),scores=out,vs_old=gain["reference"],vs_constant=gain["climatology"])

def run():
    lock=HERE/"elapsed-lock.json"
    models=train() if not lock.exists() else json.loads(lock.read_text())
    if not lock.exists():lock.write_text(json.dumps(models,indent=2)+"\n")
    previous=json.loads((HERE/"gauge-lock.json").read_text())
    cold=data("2024");out={}
    for lag in DELAYS:
        panels=[clock(period,lag) for period in ("january","february","march")]
        out[lag]={}
        for h in LEADS:
            m=models[str(lag+h)];old=previous[str(h)]
            rows=samples(cold,lag+h,5); y=rows[:,-1]
            v=np.column_stack((rows[:,0],np.zeros(len(y)),np.ones(len(y)),rows[:,1],rows[:,2],y))
            def pack(v):
                return (v,prediction(v[:,3],v[:,4],m),old_forecast(v,old),np.full(len(v),old["rate"]))
            gap=[v[h][(v[h][:,1]==0)&(v[h][:,2]==1)] for v in panels]
            out[lag][h]=dict(winter_2024=compare([pack(v)]),outages_2026=compare([pack(a) for a in gap]))
    (HERE/"elapsed-scores.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")

if __name__=="__main__":run()
