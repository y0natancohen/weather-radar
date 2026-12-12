"""Learn separate wet-minute subtypes with delayed gauge and radar inputs."""
from datetime import datetime
import json
import csv
import gzip
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import logit, softmax

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"11-gauge"))
import trial as g
from panels import PERIODS

ARMS=("direct_nll","direct_brier","amount","cluster","amount_cluster")


def design(rows, obs):
    hist, available=g.matrix(rows,obs,20)
    growth=np.array([r["growth"] for r in rows])
    lag=np.array([r["lag5"] for r in rows])
    spread=np.sqrt(np.abs(growth-np.array([r["live"] for r in rows])))
    x=np.column_stack((np.ones(len(rows)), hist[:,:4], growth, np.sign(growth-lag)*np.sqrt(abs(growth-lag)), spread))
    return x, g.base(rows,"finalist"), available


def training(h,split,obs):
    bounds=[datetime.fromisoformat(s).replace(tzinfo=g.ZONE) for s in PERIODS[split]]
    rows=[]
    cats=[]
    for r in g.load(split):
        if r["horizon"]!=h:
            continue
        t=g.issue_time(r["scan"])+h*g.MINUTE
        near=[t+j*g.MINUTE for j in (-1,0,1)]
        if near[0]<bounds[0] or near[-1]>=bounds[1] or any(z not in obs for z in near):
            continue
        before,amount,after=[obs[z] for z in near]
        wet=amount>0
        if wet!=r["y"]:
            raise ValueError("Mismatch in target minute")
        strong=amount>=.2
        linked=(before>0 or after>0)
        cats.append([int(wet),int(wet)*(1+int(strong)),int(wet)*(1+int(linked)),int(wet)*(1+int(strong)+2*int(linked))])
        rows.append(r)
    return rows,np.asarray(cats)


def parameters(x,p,w,labels,arm):
    col={"direct_nll":0,"direct_brier":0,"amount":1,"cluster":2,"amount_cluster":3}[arm]
    y=labels[:,col]
    classes=(1,2,2,4)[col]
    mass=np.bincount(y,weights=w,minlength=classes+1)[1:]+1
    shares=mass/mass.sum()
    target=np.eye(classes+1)[y]
    wt=w/w.sum()
    def objective(flat):
        beta=flat.reshape(x.shape[1],classes)
        logits=logit(p)[:,None]+np.log(shares)[None,:]+x@beta
        probs=softmax(np.column_stack((np.zeros(len(x)),logits)),axis=1)
        if arm=="direct_brier":
            q=probs[:,1]
            err=q-y
            loss=wt@(err**2)
            grad=(2*wt*err*q*(1-q))[:,None]
            ridge=.0002
        else:
            loss=-wt@np.log(probs[np.arange(len(y)),y])
            grad=wt[:,None]*(probs-target)[:,1:]
            ridge=.001
        return float(loss+ridge*(flat@flat)), (x.T@grad+2*ridge*beta).ravel()
    fit=minimize(objective,np.zeros(x.shape[1]*classes),jac=True,method="L-BFGS-B",options=dict(ftol=1e-13,gtol=1e-8,maxiter=400))
    if not fit.success:raise ValueError(fit.message)
    return dict(beta=fit.x.reshape(x.shape[1],classes).tolist(),shares=shares.tolist())


def forecast(model,x,p):
    odds=logit(p)[:,None]+np.log(model["shares"])[None,:]+x@np.array(model["beta"])
    return 1-softmax(np.column_stack((np.zeros(len(x)),odds)),axis=1)[:,0]


def fit_h(h,obs):
    a,ya=training(h,"train_old",obs)
    b,yb=training(h,"train",obs)
    xa,p,_=design(a,obs); xb,q,_=design(b,obs)
    w=np.array([r["w"] for r in a]); v=np.array([r["w"] for r in b])
    losses={}
    for arm in ARMS:
        model=parameters(xa,p,w,ya,arm)
        pred=forecast(model,xb,q)
        losses[arm]=float(np.average((pred-yb[:,0])**2,weights=v))
    winner=min(losses,key=losses.__getitem__)
    both=np.vstack((xa,xb)); ps=np.r_[p,q]; weights=np.r_[w,v]; labels=np.vstack((ya,yb))
    models={arm:parameters(both,ps,weights,labels,arm) for arm in ARMS}
    return dict(winner=winner,losses=losses,base=float(np.average((q-yb[:,0])**2,weights=v)),n=[len(a),len(b)],models=models)


def score(rows,obs,lock):
    x,p,available=design(rows,obs)
    pred={k:forecast(m,x,p) for k,m in lock["models"].items()}
    pred.update(growth=p,live=g.base(rows,"reference"),challenger=pred[lock["winner"]])
    return g.evaluate(rows,pred,available,obs)


def seasonal(split,obs):
    point=HERE.parent/"07-point"
    weights=json.loads((point/f"{split}-design.json").read_text())["weights"]
    rows=[]
    with gzip.open(point/f"{split}-features.csv.gz","rt") as stream:
        for raw in csv.DictReader(stream):
            if raw["scan_lead"]!="25":
                continue
            scan=raw["scan"]
            t=g.issue_time(scan)+15*g.MINUTE
            rows.append(dict(scan=scan,horizon=15,y=int(obs[t]>0),w=weights[scan],**{k:float(raw[k]) for k in ("growth","live","lag5")}))
    supported=json.loads((point/f"{split}-supported.json").read_text())
    if sorted(r["scan"] for r in rows)!=sorted(supported):
        raise ValueError("Unexpected radar coverage")
    return rows


def main():
    obs=g.load_minutes(HERE.parent/"07-point/cache/gauge")
    locks={str(h):fit_h(h,obs) for h in g.LEADS}
    path=HERE/"intermittency-lock.json"
    if path.exists() and json.loads(path.read_text())!=locks:raise ValueError("Lock changed")
    path.write_text(json.dumps(locks,indent=2,allow_nan=False)+"\n")
    selection=g.load("selection")
    out={"selection":{h:score([r for r in selection if r["horizon"]==h],obs,locks[str(h)]) for h in g.LEADS}}
    if out["selection"][15]["gain_vs_growth"]["brier_skill"]>0:
        for split in ("february","november"):
            rows=seasonal(split,obs)
            out[split]=score(rows,obs,locks["15"])
    subtype=min(("amount","cluster","amount_cluster"),key=locks["15"]["losses"].__getitem__)
    structured=dict(locks["15"],winner=subtype)
    structured_out={"family":subtype,"selection":score([r for r in selection if r["horizon"]==15],obs,structured)}
    if structured_out["selection"]["gain_vs_growth"]["brier_skill"]>0:
        for split in ("february","november"):
            rows=seasonal(split,obs)
            structured_out[split]=score(rows,obs,structured)
    out["exploratory_subtype"]=structured_out
    (HERE/"intermittency-scores.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    m=out["selection"][15]
    print(locks["15"]["winner"],locks["15"]["losses"],m["gain_vs_growth"],m["scores"])
    print({k:v["gain_vs_growth"]["brier_skill"] for k,v in structured_out.items() if k!="family"})

if __name__=="__main__":
    main()
