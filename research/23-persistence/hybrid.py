"""Test if a 35-minute-old gauge reading improves the exact +15 radar probability."""
import csv
import gzip
import json
import sys
import numpy as np
from scipy.special import expit,logit
from scipy.optimize import minimize_scalar
from elapsed import prediction
from gauge_backup import R,HERE,g,station_archive
sys.path.insert(0,str(R/"21-long"))
import path

ARMS=("growth","pool","wet_evidence","relative_odds")


def features(rows,obs,lock,climate):
    p=g.base(rows,"finalist");q=p.copy();known=np.zeros(len(p),bool)
    for i,r in enumerate(rows):
        t=g.issue_time(r["scan"]);hist=[obs.get(t-(35+j)*g.MINUTE) for j in range(60)]
        if None in hist:continue
        known[i]=True;tips=np.flatnonzero(np.array(hist)>0)
        q[i]=prediction(np.array([tips[0] if len(tips) else 60]),np.array([len(tips)]),lock)[0]
    ratio=np.where(known,logit(q)-logit(climate),0.)
    return p,dict(growth=np.zeros_like(p),pool=q-p,wet_evidence=np.maximum(0,ratio),relative_odds=ratio),known

def pred(p,x,arm,b):
    if arm=="pool":return p+b*x
    return expit(logit(p)+b*x)

def fit(rows,p,x,arm):
    if arm=="growth":return 0.
    y=np.array([r["y"] for r in rows]);w=np.array([r["w"] for r in rows])
    def loss(b):return np.average((pred(p,x,arm,b)-y)**2,weights=w)+.00005*b*b
    opt=minimize_scalar(loss,bounds=(0.,1.),method="bounded")
    if not opt.success:raise ValueError(opt.message)
    return float(opt.x)

def run():
    ga=json.loads((HERE/"elapsed-lock.json").read_text())["50"]
    climate=json.loads((HERE/"gauge-lock.json").read_text())["15"]["rate"]
    obs=g.load_minutes(R/"07-point/cache/gauge")
    def prepared(split):
        rows,_=path.load(split,15,obs)
        return (rows,*features(rows,obs,ga,climate))
    a,pa,xa,_=prepared("train_old");b,pb,xb,_=prepared("train")
    bp={k:fit(a,pa,xa[k],k) for k in ARMS}
    cv={k:g.brier(b,pred(pb,xb[k],k,bp[k])) for k in ARMS}
    arm=min(cv,key=cv.__getitem__)
    beta=fit(a+b,np.r_[pa,pb],np.r_[xa[arm],xb[arm]],arm)
    model=dict(arm=arm,beta=beta,development=cv)
    dest=HERE/"hybrid-lock.json"
    if dest.exists() and json.loads(dest.read_text())!=model:raise ValueError("Changed fit")
    dest.write_text(json.dumps(model,indent=2)+"\n")
    def evaluate(rows,p,x,known,obs):
        q=pred(p,x[arm],arm,beta)
        return g.evaluate(rows,dict(growth=p,live=g.base(rows,"reference"),challenger=q),known,obs)
    out={k:evaluate(*prepared(k),obs) for k in ("selection","february","november")}
    parts=[];denseobs=station_archive("16-forward")
    for period in ("january","february","march"):
        with gzip.open(R/f"21-long/{period}-raw.csv.gz","rt") as f:
            rows=[]
            for r in csv.DictReader(f):
                if r["horizon"]!="30" or r.get("supported","1")!="1" or r["y"]=="":continue
                t=g.issue_time(r["scan"])+15*g.MINUTE
                if t in denseobs:
                    rows.append(dict(scan=r["scan"],horizon=15,w=1,y=int(denseobs[t]>0),growth=float(r["growth25"]),live=float(r["live25"])))
        parts+=rows
        out["dense_"+period]=evaluate(rows,*features(rows,denseobs,ga,climate),denseobs)
    out["dense_pooled"]=evaluate(parts,*features(parts,denseobs,ga,climate),denseobs)
    (HERE/"hybrid-scores.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")

if __name__=="__main__":run()
