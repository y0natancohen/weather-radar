"""Select recalibration with both logarithmic and squared-error development checks."""
import json
from datetime import date
import numpy as np
from scipy.optimize import minimize
from scipy.special import logit, expit

from recalibrate import HERE, read, predict, features, score


def nll(y,p):
    return float(-np.log(np.where(y,p,1-p)).mean())


def fit_mixed(p,y,family,share):
    x=features(p,family)
    z=logit(p)
    bnorm=((p-y)**2).mean()
    lnorm=nll(y,p)
    def objective(b):
        q=expit(z+x@b)
        delta=q-y
        value=(1-share)*(delta@delta/len(q))/bnorm+share*nll(y,q)/lnorm+0.01*(b@b)
        grad=x.T@(delta*(2*(1-share)*q*(1-q)/bnorm+share/lnorm))/len(q)+0.02*b
        return value,grad
    opt=minimize(objective,np.zeros(x.shape[1]),jac=True,method="L-BFGS-B",bounds=[(-2,2),(-.8,2)][:x.shape[1]],options={"ftol":1e-14})
    if not opt.success: raise RuntimeError(opt.message)
    return opt.x.tolist()


def run():
    day,y,_,p,_=read("winter")
    d=day-date(2025,1,5).toordinal()
    base_brier=float(((p-y)**2).mean())
    base_nll=nll(y,p)
    candidates=[]
    for family in ("unchanged","offset","slope_and_offset"):
        for share in ((0.,) if family=="unchanged" else (0.,0.5,1.)):
            q=p.copy()
            for start in range(0,56,14):
                train=(d<start-1)|(d>=start+15)
                val=(d>=start)&(d<start+14)
                q[val]=predict(p[val],family,fit_mixed(p[train],y[train],family,share))
            candidates.append(dict(family=family,share=share,brier=float(((q-y)**2).mean()),nll=nll(y,q)))
    winner=min((c for c in candidates if c["nll"]<=base_nll+1e-12),key=lambda c:c["brier"])
    lock=dict(**winner,coefficients=fit_mixed(p,y,winner["family"],winner["share"]),base_brier=base_brier,base_nll=base_nll,arms=candidates)
    f=HERE/"dual-lock.json"
    if f.exists() and json.loads(f.read_text())!=lock: raise ValueError("Changed lock")
    f.write_text(json.dumps(lock,indent=2)+"\n")
    parts={k:read(k) for k in ("january","february","march")}
    scores={k:score([v],lock) for k,v in parts.items()}
    scores["pooled"]=score(list(parts.values()),lock)
    (HERE/"dual-scores.json").write_text(json.dumps(scores,indent=2,allow_nan=False)+"\n")

if __name__=="__main__":run()
