"""Replay 10-minute ground observations with publication delay against a frozen radar field."""
import hashlib,json,sys
from datetime import datetime,timedelta,timezone
from functools import lru_cache
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np
import cv2

HERE=Path(__file__).resolve().parent
RESEARCH=HERE.parents[1]
sys.path.insert(0,str(RESEARCH))
from models import counts,CENTRAL
from study import HOME,clean
from judge import metrics,compare,safe,judge

BANK=RESEARCH/"05-sequence/cache"
FIELDS=("coast_rain30","dagan_rain30","coast_rh","dagan_rh","dagan_pressure","pressure_trend60","coast_ws","coast_wd","coast_ws_change30","coast_rh_change30")
ARM_NAMES=("rain_recent","rain_trend","humidity","pressure","wind_shift","multi_ridge")
SCALES=(-.10,-.05,.05,.10)
CUT=[.35,.35,.35,.3,.3]
LEADS=[5,10,15,30,60]
DATE="%Y%m%d%H%M"
YX=np.indices((66,66),dtype=np.float32)

@lru_cache(maxsize=1)
def obs():
    return json.loads((HERE/"cache/observations.json").read_text())

def as_winter(stamp):
    return datetime.strptime(stamp,DATE).replace(tzinfo=ZoneInfo("Asia/Jerusalem")).astimezone(timezone(timedelta(hours=2))).replace(tzinfo=None)

@lru_cache(maxsize=10000)
def inputs(stamp,lag=30):
    cutoff=as_winter(stamp)-timedelta(minutes=lag)
    cutoff-=timedelta(minutes=cutoff.minute%10)
    data=obs()
    def value(sid,key,back):
        row=data.get(sid+"/"+(cutoff-timedelta(minutes=back)).strftime(DATE),{})
        v=row.get(key)
        if v in (None,"","-"):return np.nan
        return float(v)
    def rain(sid,back):
        return sum(value(sid,"Rain",i+back) for i in (0,10,20))
    a,b=rain("178",0),rain("54",0)
    vals=[a,b,value("178","RH",0),value("54","RH",0),value("54","BP",0),
          value("54","BP",0)-value("54","BP",60),value("178","WS",0),value("178","WD",0),
          value("178","WS",0)-value("178","WS",30),value("178","RH",0)-value("178","RH",30)]
    return {**dict(zip(FIELDS,vals)), "coast_rain_change30":a-rain("178",30),
            "source_end_fixed_UTC2":cutoff.strftime(DATE)}

def standardized(x):
    return np.array([np.log1p(x["coast_rain30"]),np.log1p(x["dagan_rain30"]),(x["coast_rh"]-75)/15,
                     (x["dagan_rh"]-75)/15,(x["dagan_pressure"]-1013)/6,x["pressure_trend60"],
                     x["coast_ws"] / 6,x["coast_ws_change30"]/3,x["coast_rh_change30"]/8,
                     x["coast_rain_change30"]],dtype=float)

def features(stamps):
    return np.asarray([standardized(inputs(s)) for s in stamps])

def fit(folder,stamps):
    design=features(stamps)
    mean=np.nanmean(design,axis=0)
    total=np.zeros((5,len(mean)))
    square=np.zeros((5,len(mean),len(mean)))
    weights=np.where(CENTRAL,.6/CENTRAL.sum(),.4/(~CENTRAL).sum())
    for stamp,raw in zip(stamps,design):
        xf=np.nan_to_num(raw-mean)
        with np.load(folder/(stamp+".npz")) as z:
            p,y=z["combined"],z["truth"]
        derivative=4*p*(1-p)
        total+=np.sum(weights*derivative*(y.astype(float)-p),axis=(1,2))[:,None]*xf
        square+=np.sum(weights*derivative**2,axis=(1,2))[:,None,None]*np.outer(xf,xf)
    beta=np.stack([np.linalg.solve(a+10*np.eye(len(mean)),b) for a,b in zip(square,total)])
    return dict(mean=mean.tolist(),beta=beta.tolist())

def field(p,x,arm,minute,vx,vy,fit):
    name,scale=arm
    if name=="radar":return p
    if name in ("wind_shift","speed_only","wind_only","stale_wind","bounded_wind"):
        if name=="bounded_wind" and minute not in (15,20,25,30):return p
        wind,deg=x["coast_ws"],x["coast_wd"]
        if not np.isfinite(wind+deg):return p
        rad=np.deg2rad(deg)
        # Pixel side ~0.61km; speed is m/s, radar motion is pixels per five minutes.
        u=-np.sin(rad)*wind*300/610
        v=np.cos(rad)*wind*300/610
        if name=="speed_only": u,v=0.,0.
        if name=="wind_only": vx,vy=0.,0.
        dx=np.clip((u-vx)*minute/5*scale,-4,4).astype(np.float32)
        dy=np.clip((v-vy)*minute/5*scale,-4,4).astype(np.float32)
        return cv2.remap(p,YX[1]-dx,YX[0]-dy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    if name=="rain_recent":s=np.clip(np.log1p(x["coast_rain30"]+x["dagan_rain30"])-.2,-1,1)
    elif name=="rain_trend":s=np.tanh(x["coast_rain_change30"])
    elif name=="humidity":s=np.clip((x["coast_rh"]-75)/20 + x["coast_rh_change30"]/20,-1,1)
    elif name=="pressure":s=np.clip(-x["pressure_trend60"]/1.5,-1,1)
    elif name=="multi_ridge":
        design=np.nan_to_num(standardized(x)-np.array(fit["mean"]))
        coeff=np.array([np.interp(minute,LEADS,b) for b in np.array(fit["beta"]).T])
        s=np.clip(np.dot(coeff,design),-.18,.18)
    else: raise KeyError(name)
    if not np.isfinite(s):return p
    return np.clip(p+scale*s*4*p*(1-p),0,1)

def predict(z,stamp,minute,lock,lag=30):
    i=list(z["minutes"]).index(minute)
    return field(z["combined"][i],inputs(stamp,lag),lock["winner"],minute,z["vx"][i],z["vy"][i],lock["fit"])

def evaluate(split,arms,fit,lag=30):
    folder=BANK/split
    stamps=json.loads((folder/"index.json").read_text())
    epoch={"dev":datetime(2025,11,24),"selection":datetime(2025,12,22)}.get(split,datetime(2024,11,10))
    days=28 if split in ("dev","selection") else 56
    result=None
    errors={str(a):{"central_fp_to_dry":0,"central_wet_to_fn":0,"central_dry_to_fp":0,"central_fn_to_wet":0,
                     "wet_source_changes":[0,0,0,0],"dry_source_changes":[0,0,0,0],"worst_cases":[]} for a in arms}
    for stamp in stamps:
        day=(datetime.strptime(stamp,DATE)-epoch).days
        with np.load(folder/(stamp+".npz")) as z:
            mins=z["minutes"];p=z["combined"];truth=z["truth"].astype(bool);vx=z["vx"];vy=z["vy"];cut=z["cutoff"]
        if result is None: result=np.zeros((len(arms),days,len(mins),3,5))
        x=inputs(stamp,lag)
        for i,m in enumerate(mins):
            for j,a in enumerate(arms):
                weather=inputs(stamp,lag+1440) if a[0]=="stale_wind" else x
                q=field(p[i],weather,a,m,vx[i],vy[i],fit)
                pred=q>=cut[i];base=p[i]>=cut[i]
                result[j,day,i]+=counts(pred,q,truth[i],HOME)
                if m==15 and j>0:
                    masks=(base & ~pred & ~truth[i],base & ~pred & truth[i],~base & pred & ~truth[i],~base & pred & truth[i])
                    vals=[int(np.sum(CENTRAL & ms)) for ms in masks]
                    e=errors[str(a)]
                    for k,v in zip(list(e)[:4],vals):e[k]+=v
                    bucket="wet_source_changes" if x["coast_rain30"]>0 else "dry_source_changes"
                    e[bucket]=[x+y for x,y in zip(e[bucket],vals)]
                    extra=vals[1]+vals[2]-vals[0]-vals[3]
                    if extra>0:
                        e["worst_cases"].append((extra,stamp,vals))
                        e["worst_cases"]=sorted(e["worst_cases"],reverse=True)[:3]
    return result,errors

def dump(name,data): (HERE/name).write_text(json.dumps(clean(data),indent=2,allow_nan=False))
def summary(nums,arms):return {str(k):dict(metrics=metrics(a),delta=compare(a,nums[0])) for k,a in zip(arms,nums)}

def run():
    raw=json.loads((BANK/"dev/index.json").read_text())
    fit_data=fit(BANK/"dev",raw)
    base=("radar",0)
    all_arms=[base]+[(name,scale) for name in ARM_NAMES for scale in ((.5,1.,1.5) if name=="multi_ridge" else SCALES)]
    dev,_=evaluate("dev",all_arms,fit_data)
    d=summary(dev,all_arms)
    choices=[max([a for a in all_arms if a[0]==name],key=lambda a:d[str(a)]["delta"]["gain15"]) for name in ARM_NAMES]
    dump("development.json",d)
    sel,err=evaluate("selection",[base,*choices],fit_data)
    ss=summary(sel,[base,*choices]);dump("selection.json",dict(arms=ss,errors=err))
    acceptable=[a for a in choices if safe(ss[str(a)]["delta"])]
    pool=acceptable or choices
    best=max(pool,key=lambda a:ss[str(a)]["delta"]["gain15"])
    lock=dict(winner=best,fit=fit_data,source_coverage="all valid radar origins, missing channels neutral",lag_minutes=30,
              selection=ss[str(best)]["delta"],sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    dump("locked.json",lock)
    print("LOCK",lock["winner"],lock["selection"],flush=True)
    verify_frozen(lock)

def verify_frozen(lock):
    base=("radar",0);best=tuple(lock["winner"]);fit_data=lock["fit"]
    blind,err=evaluate("blind",[base,best],fit_data)
    b=summary(blind,[base,best])
    verdict=judge(lock["selection"],blind[[1,0]],len(json.loads((BANK/"blind/index.json").read_text()))>=179 and bool(np.count_nonzero(blind[0,:,2,0,2])>=4))
    dump("blind.json",dict(arms=b,errors=err,judge=verdict,days=blind.tolist()))
    for split in ("warning20","warning25"):
        w,e=evaluate(split,[base,best],fit_data)
        dump(split+".json",dict(metrics=[metrics(v) for v in w]))
    slow,e=evaluate("blind",[base,best],fit_data,lag=60)
    dump("sensitivity.json",summary(slow,[base,best]))
    print("BLIND",verdict,flush=True)

if __name__=="__main__":
    if (HERE/"locked.json").exists():
        verify_frozen(json.loads((HERE/"locked.json").read_text()))
    else:
        run()
