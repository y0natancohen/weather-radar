"""Estimate whether rain observed at Ashdod can reach Tel Aviv in the forecast time."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timedelta
import json
import subprocess
import sys
import numpy as np
from scipy.special import expit,logit
import joint as j

HERE=j.HERE
PORT=(31.8342,34.6377);COAST=j.n.COAST
OFFSET=np.array([(COAST[1]-PORT[1])*111.195*np.cos(np.deg2rad((COAST[0]+PORT[0])/2)),(COAST[0]-PORT[0])*111.195])
ARMS=("no_port","wet_port","toward","arrival_8km","arrival_18km","toward_and_regional")

def wind(year):
    start,end=j.n.station_bounds(year)
    folder=HERE/"work/port";folder.mkdir(exist_ok=True)
    f=folder/(year+".json")
    if not f.exists():
        url=f"https://ims.gov.il/en/envista_station_all_data_time_range/124/WS&WD/{start:%Y%m%d%H%M}/{end:%Y%m%d%H%M}/1/W/C/M/W"
        raw=subprocess.check_output(["curl","-fsSL","--compressed","--retry","2","--connect-timeout","8","--max-time","50",url])
        rec=json.loads(raw)["data"]["records"]
        if not rec or any(r["sid"]!="124" or r["sname"]!="Ashdod Port" for r in rec):raise ValueError("Unexpected port data")
        tmp=f.with_suffix(".tmp");tmp.write_bytes(raw);tmp.replace(f)
    a=np.full((j.n.span(year)//10+1,2),np.nan);seen=set()
    for r in json.loads(f.read_bytes())["data"]["records"]:
        t=datetime.strptime(r["date_for_sort"],"%Y%m%d%H%M").replace(tzinfo=j.n.STANDARD)
        idx=int((t-start)/j.n.MINUTE)
        if idx%10 or not 0<=idx//10<len(a) or idx in seen:raise ValueError("Invalid wind timestamp")
        seen.add(idx)
        for i,key in enumerate(("WS","WD")):
            if r[key] not in (None,"-"):
                val=float(r[key]);a[idx//10,i]=val
                if not np.isfinite(val) or val<0 or (key=="WD" and val>360):raise ValueError("Invalid wind")
    return a

def panel(year):
    coast=j.n.coastal(year);v=j.panel(year);rain,_=j.south.retrieve(year);velocity=wind(year)
    t=np.arange(110,len(coast),10);e=t-50;ok=np.r_[0,np.cumsum(np.isfinite(coast))]
    t=t[(ok[e+1]-ok[e-59]==60)&np.isfinite(coast[t])]
    idx=(t-15-55)[:,None]//10-np.arange(6)
    known=(idx>=0).all(axis=1);idx=np.maximum(0,idx)
    a=rain[idx];ws=velocity[idx,0];wd=np.deg2rad(velocity[idx,1])
    valid=known&np.isfinite(a).all(axis=1)
    rain_any=valid&np.any(a>0,axis=1);signal=rain_any&v["dry"]
    wok=valid&np.isfinite(ws+wd).all(axis=1)
    age=(t[:,None]-idx*10+5)*60/1000
    dx=-ws*np.sin(wd)*age;dy=-ws*np.cos(wd)*age
    d=np.hypot(dx-OFFSET[0],dy-OFFSET[1]);direction=(-np.sin(wd)*OFFSET[0]-np.cos(wd)*OFFSET[1])/np.linalg.norm(OFFSET)
    toward=signal&wok&np.any((a>0)&(direction>.5)&(ws>=1),axis=1)
    def kernel(sigma):
        k=np.max(np.where(a>0,np.exp(-.5*(d/sigma)**2),0),axis=1)
        return np.where(signal&wok,k,0)
    v["port"]=dict(no_port=np.zeros((len(t),1)),wet_port=signal[:,None],toward=toward[:,None],arrival_8km=kernel(8)[:,None],
                   arrival_18km=kernel(18)[:,None],toward_and_regional=np.column_stack((signal,toward)))
    v["toward"]=toward;v["potential"]=signal;v["wind_ready"]=wok
    return v

def fitbase(vs,m):
    x=np.vstack([v["x"][m["local"]] for v in vs]);y=np.concatenate([v["rows"][:,-1] for v in vs])
    return j.fit(x,y)
def coef(vs,m,b,arm):
    return j.n.fit(np.concatenate([expit(v["x"][m["local"]]@b) for v in vs]),np.vstack([v["port"][arm] for v in vs]),np.concatenate([v["rows"][:,-1] for v in vs]),"nll") if arm!="no_port" else [0.]
def freeze(pans,m):
    cv={k:[] for k in ARMS}
    for year,v in pans.items():
        train=[s for k,s in pans.items() if k!=year];b=fitbase(train,m)
        p=expit(v["x"][m["local"]]@b)
        for k in ARMS:
            q=expit(logit(p)+v["port"][k]@coef(train,m,b,k))
            cv[k].append(float(np.mean((q-v["rows"][:,-1])**2)))
    winner=min(cv,key=lambda k:np.mean(cv[k]))
    parts=list(pans.values())
    return dict(winner=winner,cv=cv,all_coefs={arm:coef(parts,m,m["coef"],arm) for arm in ARMS},port=PORT,coast=COAST,station_delay=55)
def run(years):
    dest=HERE/"port-lock.json";model=json.loads((HERE/"joint-lock.json").read_text())
    if not dest.exists():
        with ThreadPoolExecutor(2) as pool:train=dict(zip(j.TRAIN,pool.map(panel,j.TRAIN)))
        fit=freeze(train,model);dest.write_text(json.dumps(fit,indent=2)+"\n")
    fit=json.loads(dest.read_text());out={}
    for year in years:
        v=panel(year);local=expit(v["x"][model["local"]]@model["coef"])
        out[year]={}
        for arm in ARMS:
            q=expit(logit(local)+v["port"][arm]@fit["all_coefs"][arm])
            m=j.n.compare([(v["rows"],q,local,v["growth"])])
            out[year][arm]=dict(**m,wind_ready=int(v["wind_ready"].sum()),possible=int(v["potential"].sum()),
                toward=int(v["toward"].sum()),toward_wet=int(v["rows"][v["toward"],-1].sum()),changed=int((np.abs(q-local)>1e-8).sum()))
    (HERE/"port-scores.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
if __name__=="__main__":run(sys.argv[1:] or ("2022","2022fall","2026"))
