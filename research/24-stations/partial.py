"""Bound paired one-minute Brier skill when rainy ten-minute blocks lack minute labels."""
import json
import numpy as np
from scipy.special import expit
import joint as j

def bounds(y,p,q):
    known=np.isfinite(y);unknown=~known
    pl=np.sum((p[known]-y[known])**2);ql=np.sum((q[known]-y[known])**2)
    pp=p[unknown];qq=q[unknown]
    def ratio(maximize):
        def diff(r):
            zero=qq**2-r*pp**2;one=(1-qq)**2-r*(1-pp)**2
            return ql-r*pl+(np.maximum(one,zero) if maximize else np.minimum(one,zero)).sum()
        low=0.;hi=1.
        while diff(hi)>0:hi*=2
        for _ in range(65):
            mid=(low+hi)/2
            if diff(mid)>0:low=mid
            else:hi=mid
        return (low+hi)/2
    delta0=pp**2-qq**2;delta1=(1-pp)**2-(1-qq)**2
    return dict(n=len(y),known=int(known.sum()),unknown=int(unknown.sum()),known_wet=int(np.sum(y[known])),
                observed_only_skill=float(1-ql/pl),possible_skill=[1-ratio(True),1-ratio(False)],
                possible_absolute_gain=[float((pl-ql+f(delta0,delta1).sum())/len(y)) for f in (np.minimum,np.maximum)])

def run():
    m=json.loads((j.HERE/"joint-lock.json").read_text());result={}
    for year in ("2024","2021"):
        v=j.panel(year,keep_unknown=True);rows=v["rows"];local=expit(v["x"][m["local"]]@m["coef"])
        pred=expit(v["x"][m["local"]]@m["coef"]+v["z"][m["region"]]@m["rcoef"])
        y=rows[:,-1].copy()
        if year=="2024":
            available=np.isfinite(y);orig=y[available].copy()
            total=j.n.coastal(year);target=np.arange(110,len(total),10);end=target-50;ok=np.r_[0,np.cumsum(np.isfinite(total))]
            target=target[ok[end+1]-ok[end-59]==60]
            rain=np.array([np.any(total[t-9:t+1]>0) for t in target])
            y[rain]=np.nan
            truth=1-np.mean((pred[available]-orig)**2)/np.mean((v["growth"][available]-orig)**2)
            check=bounds(y[available],v["growth"][available],pred[available])
            if not check["possible_skill"][0]<=truth<=check["possible_skill"][1]:raise ValueError("Masking test excluded observed skill")
            result["2024_masking_test"]=dict(actual_skill=float(truth),**check)
        else:
            result["2021"]=dict(vs_local=bounds(y,local,pred),vs_original=bounds(y,v["growth"],pred))
    (j.HERE/"partial-labels.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")

if __name__=="__main__":run()
