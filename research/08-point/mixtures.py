"""Conditional combinations and residual calibration of frozen radar probabilities."""
import csv
from datetime import datetime, timedelta
from functools import lru_cache
import gzip
import json
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

HERE=Path(__file__).resolve().parent
PREV=HERE.parent/"07-point"
sys.path.insert(0,str(PREV))
from observations import load_minutes
from tournament import records

TZ=ZoneInfo("Asia/Jerusalem")
H=(5,10,15,30,60)
OLD=json.loads((PREV/"lock.json").read_text())

def base(rows,key):
    lock=OLD[key]
    column=lock["spec"]["columns"][0]
    result=[]
    for r in rows:
        params=lock["maps"][f'10/{r["horizon"]}']
        z=(float(r[column])-params["mean"][0])/params["scale"][0]
        result.append(expit(params["beta"][0]+params["beta"][1]*np.clip(z,-10,10)))
    return np.array(result)

@lru_cache(maxsize=1)
def observations():
    return load_minutes(PREV/"cache/gauge")

@lru_cache(maxsize=30000)
def delayed(scan):
    t=datetime.strptime(scan,"%Y%m%d%H%M").replace(tzinfo=TZ)
    v=[observations().get(t-timedelta(minutes=j)) for j in range(30,150)]
    return [float(np.mean(np.array(v[:n])>0)) if None not in v[:n] else 0 for n in (30,120)]

def arrays(rows):
    live=base(rows,"reference");growth=base(rows,"finalist")
    values={k:np.array([float(r[k]) for r in rows]) for k in ("live","growth","spatial","max5","lag5")}
    def gauge(r):
        if "tip30" not in r:return delayed(r["scan"])
        return [float(r[k]) if r[k] not in ("",None) else 0. for k in ("tip30","tip120")]
    recent,history=np.array([gauge(r) for r in rows]).T
    return live,growth,dict(offset=np.ones(len(rows)),disagree=values["live"]-values["growth"],
        edge=values["max5"]-values["spatial"],trend=values["growth"]-values["lag5"],
        middle=4*growth*(1-growth),faint=np.exp(-8*values["growth"]),
        recent=np.sqrt(recent),history=np.sqrt(history),
        supported=values["spatial"]*np.sqrt(recent),
        isolated=(values["max5"]-values["growth"])*np.exp(-15*recent))

def weighted(y,p,w):
    return dict(brier=float(np.average((p-y)**2,weights=w)),
        wet=float(np.average(((p-y)**2)*y,weights=w)),
        dry=float(np.average(((p-y)**2)*(1-y),weights=w)))

def fit(rows,arm):
    live,growth,features=arrays(rows)
    w=np.array([r["w"] for r in rows],float);y=np.array([r["y"] for r in rows])
    if arm["mode"]=="mix":
        diff=live-growth
        region=np.array(features[arm["gate"]]>arm["cut"]) if arm["gate"] else np.ones(len(y),bool)
        diff=diff*region
        coeff=np.clip((w*diff)@(y-growth)/max(1e-12,(w*diff)@diff),0,1)
        return dict(coef=float(coeff))
    x=np.stack([features[k] for k in arm["cols"]],1)
    w/=w.sum();z=logit(growth)
    def objective(beta):
        p=expit(z+x@beta)
        e=p-y
        penalty=arm["penalty"]
        return w@(e*e)+penalty*(beta@beta),2*x.T@(w*e*p*(1-p))+2*penalty*beta
    res=minimize(objective,np.zeros(x.shape[1]),jac=True,method="L-BFGS-B",bounds=[(-3,3)]*x.shape[1],options={"ftol":1e-14,"gtol":1e-10})
    if not res.success:raise ValueError(res.message)
    return dict(beta=res.x.tolist())

def predict(rows,model):
    live,growth,features=arrays(rows)
    out=growth.copy()
    keys=np.array([int(r["horizon"]) for r in rows])
    arm=model["arm"]
    for lead in np.unique(keys):
        ix=keys==lead;v=model["params"][str(lead)]
        if arm["mode"]=="mix":
            gate=(features[arm["gate"]][ix]>arm["cut"]) if arm["gate"] else 1
            out[ix]+=v["coef"]*(live[ix]-growth[ix])*gate
        else:
            x=np.stack([features[k][ix] for k in arm["cols"]],1)
            out[ix]=expit(logit(growth[ix])+x@v["beta"])
    return out

def examples(rows,p):
    y=np.array([r["y"] for r in rows]);w=np.array([r["w"] for r in rows]);g=base(rows,"finalist")
    gain=w*((y-g)**2-(y-p)**2)
    return [dict(scan=rows[i]["scan"],observed=int(y[i]),weight=int(w[i]),original=float(g[i]),candidate=float(p[i]),weighted_gain=float(gain[i]))
            for i in np.argsort(gain)[:4]]

def main():
    def dataset(split):
        return [dict(scan=r["scan"],horizon=r["horizon"],y=r["y"],w=r["w"],**r["features"]) for r in records(split) if r["age"]==10]
    train=dataset("train_old")+dataset("train");sel=dataset("selection")
    hold=[r for r in train if "20241229"<=r["scan"][:8]<="20250104" or "20251215"<=r["scan"][:8]<="20251221"]
    fit_rows=[r for r in train if r["scan"][:8]<"20241228" or "20251124"<=r["scan"][:8]<"20251214"]
    def trial(arm):
        metrics=[];models=[]
        for fitting,testing in ((fit_rows,hold),(train,sel)):
            model=dict(arm=arm,params={str(h):fit([r for r in fitting if r["horizon"]==h],arm) for h in H})
            p=predict(testing,model)
            scores={}
            for h in H:
                ix=np.array([r["horizon"]==h for r in testing]);sub=[r for r in testing if r["horizon"]==h]
                scores[str(h)]=weighted(np.array([r["y"] for r in sub]),p[ix],np.array([r["w"] for r in sub]))
                if h==15:scores[str(h)]["worst"]=examples(sub,p[ix])
            metrics.append(scores);models.append(model)
        return dict(name=arm["name"],development=metrics[0],selection=metrics[1],model=models[1])
    runs=[]
    for gate,cut in ((None,0),("disagree",0),("trend",0),("edge",.2),("middle",.25),("faint",.5)):
        runs.append(trial(dict(name="Blend "+str(gate),mode="mix",gate=gate,cut=cut)))
    buckets=[["offset"],["offset","middle"],["offset","disagree","edge"],["offset","trend","edge","faint"],
             ["offset","recent","history"],["offset","middle","recent","supported"],["offset","isolated","disagree","history"]]
    for cols in buckets:
        runs.append(trial(dict(name="Residual "+" + ".join(cols),mode="residual",cols=cols,penalty=.0001)))
    best=min(runs[6:],key=lambda r:r["development"]["15"]["brier"])
    cols=best["model"]["arm"]["cols"]
    for penalty in (.00001,.0005,.002):
        runs.append(trial(dict(name="Shrinkage "+str(penalty),mode="residual",cols=cols,penalty=penalty)))
    picked=min(runs,key=lambda r:r["selection"]["15"]["brier"])
    (HERE/"mixture-lock.json").write_text(json.dumps(dict(winner=picked["name"],model=picked["model"],selection=picked["selection"],rounds=runs),indent=1))
    print(len(runs),picked["name"],picked["selection"]["15"]["brier"])

if __name__=="__main__":main()
