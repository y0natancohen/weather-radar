"""Evaluate rain at the actual coastal gauge in a five-minute bin at +15 minutes."""
from collections import Counter
from datetime import datetime,timedelta
from functools import lru_cache
import gzip,json
import numpy as np
from scipy.special import expit
from gauge import positions
from study_surface import HERE,BANK,inputs,as_winter,DATE,dump
from acquire import CACHE
from surface_truth import train,measures

@lru_cache(maxsize=7)
def minute_rows(period_start,period_end):
    rows={}
    for p in CACHE.glob("minute-*.json.gz"):
        parts=p.name[:-8].split("-")
        if not(len(parts)==3 and parts[1].isdigit()):continue
        if parts[2]<period_start or parts[1]>period_end:continue
        for r in json.loads(gzip.decompress(p.read_bytes()))["data"]["records"]:
            key=datetime.fromisoformat(r["orig_winter_date"]).strftime(DATE)
            if period_start<=key<=period_end and r["Rain_1_min"] is not None:
                rows[key]=float(r["Rain_1_min"])
    return rows

def cases(stamps,folder):
    earliest=(as_winter(min(stamps))+timedelta(minutes=11)).strftime(DATE)
    latest=(as_winter(max(stamps))+timedelta(minutes=15)).strftime(DATE)
    data=minute_rows(earliest,latest)
    xlist=[];labels=[];times=[]
    for stamp in stamps:
        t=as_winter(stamp)
        bins=[(t+timedelta(minutes=j)).strftime(DATE) for j in range(11,16)]
        if not all(k in data for k in bins):continue
        with np.load(folder/(stamp+".npz")) as z:
            p=z['combined'];mins=list(z["minutes"]);c=p[mins.index(15)];before=p[mins.index(10)]
        y,x=positions["178"]
        raw=[c[y,x],c[y-1:y+2,x-1:x+2].mean(),c[y-2:y+3,x-2:x+3].max(),
             max(before[y,x],c[y,x]),(before[y-1:y+2,x-1:x+2].mean()+c[y-1:y+2,x-1:x+2].mean())/2]
        w=inputs(stamp)
        raw.extend((np.log1p(w["coast_rain30"]),np.log1p(w["dagan_rain30"]),(w["coast_rh"]-75)/15,
                    (w["dagan_rh"]-75)/15,w["pressure_trend60"],(w["coast_ws"]-5)/5))
        xlist.append(raw);labels.append(sum(data[k] for k in bins)>0);times.append(stamp)
    X=np.array(xlist);X=np.nan_to_num(X)
    return X,np.array(labels),times

def get(split):
    return cases(json.loads((BANK/split/"index.json").read_text()),BANK/split)

def probs(spec,X):
    if spec['type']=='fixed':return X[:,spec["column"]]
    v=X.copy();v[:,:5]=np.log(np.clip(v[:,:5],.01,.99)/(1-np.clip(v[:,:5],.01,.99)))
    return expit(spec["beta"][0]+v[:,spec["columns"]]@spec["beta"][1:])

def assessment(name,model,data):
    X,y,ts=data;p=probs(model,X);a=measures(p,y,model["threshold"]);pred=p>=model["threshold"]
    a["false_alert_origins"]=[str(t) for t in np.array(ts)[pred & ~y]]
    a["missed_origins"]=[str(t) for t in np.array(ts)[~pred & y]]
    return a

def bootstrap(data,base,new):
    X,y,ts=data;p=probs(base,X);q=probs(new,X)
    dates=[datetime.strptime(s,DATE) for s in ts]
    indices=np.array([(t.date()-min(dates).date()).days//2 for t in dates])
    n=indices.max()+1;rng=np.random.default_rng(42);result=[]
    for _ in range(2000):
        wt=np.bincount(rng.integers(n,size=n),minlength=n)[indices]
        if wt.sum():result.append(np.average((p-y)**2-(q-y)**2,weights=wt))
    return np.quantile(result,[.025,.975]).tolist()

def main():
    dev,sel=get("dev"),get("selection")
    models={"fixed_point_035":dict(type="fixed",column=0,threshold=.35)}
    for i,name in enumerate(("point","spatial_mean3","spatial_max5","time_max","space_time_mean")):
        q=dev[0][:,i]
        threshold=max(np.arange(.15,.61,.05),key=lambda v:measures(q,dev[1],v)['csi'])
        models[name]=dict(type="fixed",column=i,threshold=float(threshold))
    for name,columns in (("log_point",[0]),("log_spacetime",list(range(5))),("log_spacetime_stations",list(range(11)))):
        X=dev[0].copy();X[:,:5]=np.log(np.clip(X[:,:5],.01,.99)/(1-np.clip(X[:,:5],.01,.99)))
        beta=train(X[:,columns],dev[1])
        model=dict(type="logistic",columns=columns,beta=beta.tolist(),threshold=.35)
        pd=probs(model,dev[0])
        model["threshold"]=float(max(np.arange(.10,.65,.05),key=lambda c:measures(pd,dev[1],c)["csi"]))
        models[name]=model
    selection={k:assessment(k,m,sel) for k,m in models.items()}
    logistic=[k for k in models if models[k]["type"]=="logistic"]
    best_prob=min(logistic,key=lambda k:selection[k]["brier"])
    best_fixed=max([k for k in models if models[k]["type"]=="fixed"],key=lambda k:selection[k]["csi"])
    dump("gauge15-lock.json",dict(probability=best_prob,categorical=best_fixed,models=models,target="station 299 (origin+10m,origin+15m]"))
    blind=get("blind")
    inspect=set(("fixed_point_035","log_spacetime",best_prob,best_fixed))
    res={k:assessment(k,models[k],blind) for k in inspect}
    for k in inspect:
        res[k]["Brier_gain_vs_log_spacetime_2day_CI"]=bootstrap(blind,models["log_spacetime"],models[k])
    dump("gauge15-results.json",dict(development={k:assessment(k,m,dev) for k,m in models.items()},selection=selection,winter=res))
    print(best_prob,best_fixed,[(k,{q:v[q] for q in ("wet","cases","hits","false_alerts","misses","brier","csi")}) for k,v in res.items()],flush=True)
if __name__=="__main__":main()
