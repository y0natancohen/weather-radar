"""Test station rain activity before the latest hour as a separate storm signal."""
import json
from datetime import date,datetime
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit,logit
from elapsed import HERE,R,data,fit,prediction,compare,g,ARMS
from gauge_backup import station_archive

LOOK=50
WINDOWS=(0,360,1440)

def vectors(values,start,step):
    idx=np.arange(len(values));finite=np.isfinite(values);wet=values>0
    good=np.r_[0,np.cumsum(finite)];rain=np.r_[0,np.cumsum(wet)]
    last=np.maximum.accumulate(np.where(wet,idx,-9999))
    t=idx[(idx>=60+LOOK)&(idx%step==0)&finite];e=t-LOOK
    ok=good[e+1]-good[e-59]==60;t=t[ok];e=e[ok]
    rows=np.column_stack((start+t//1440,np.minimum(60,e-last[e]),rain[e+1]-rain[e-59],wet[t]))
    extra={0:np.zeros(len(rows))}
    for window in WINDOWS[1:]:
        right=e-59;left=np.maximum(0,right-window)
        n=good[right]-good[left];k=rain[right]-rain[left]
        available=n>=.95*window
        extra[window]=np.where(available,np.log1p(100*k/np.maximum(n,1)),0.)
    return rows,extra

def calibrate(p,x,y):
    def obj(b):
        q=expit(logit(p)+b*x)
        return np.mean((q-y)**2)+.0002*b*b
    res=minimize_scalar(obj,bounds=(-1,1),method="bounded")
    if not res.success:raise ValueError(res.message)
    return float(res.x)

def run():
    elapsed=json.loads((HERE/"elapsed-lock.json").read_text())[str(LOOK)]
    rate=json.loads((HERE/"gauge-lock.json").read_text())["15"]["rate"]
    v=data("2025")[0];rows,extra=vectors(v,0,1);day=rows[:,0];y=rows[:,-1]
    cv={w:np.full(len(rows),np.nan) for w in WINDOWS}
    for start in range(0,56,14):
        a=(day<start-1)|(day>=start+15);b=(day>=start)&(day<start+14)
        model=dict(family=elapsed["family"],coef=fit(rows[a],elapsed["family"]))
        p=prediction(rows[:,1],rows[:,2],model)
        for w,x in extra.items():
            beta=calibrate(p[a],x[a],y[a]) if w else 0.
            cv[w][b]=expit(logit(p[b])+beta*x[b])
    if not all(np.isfinite(q).all() for q in cv.values()):raise ValueError("Missing fold predictions")
    scores={w:float(((q-y)**2).mean()) for w,q in cv.items()}
    w=min(scores,key=scores.__getitem__)
    p=prediction(rows[:,1],rows[:,2],elapsed)
    model=dict(hours=w/60,coef=calibrate(p,extra[w],y) if w else 0.,development=scores)
    dest=HERE/"memory-lock.json";encoded=json.dumps(model,indent=2)+"\n"
    if dest.exists() and dest.read_text()!=encoded:raise ValueError("Changed model")
    dest.write_text(encoded)
    obs=station_archive("16-forward")
    origin=datetime(2026,1,19,tzinfo=g.ZONE)
    vals=np.array([obs.get(origin+i*g.MINUTE,np.nan) for i in range(56*1440)])
    out={}
    for name,values,start in (("winter_2024",data("2024")[0],date(2024,1,1)),("forward_2026",vals,origin.date())):
        rows,extra=vectors(values,start.toordinal(),5)
        p=prediction(rows[:,1],rows[:,2],elapsed)
        q=expit(logit(p)+model["coef"]*extra[w])
        m=compare([(rows,q,p,np.full(len(p),rate))])
        m["adjusted"]=int(np.sum(np.abs(q-p)>1e-10))
        out[name]=m
    (HERE/"memory-scores.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")

if __name__=="__main__":run()
