"""Test whether inland rainfall and wind direction refine the coastal radar probabilities."""
import csv
from datetime import timedelta, timezone
import gzip
import json
from pathlib import Path
import sys
from functools import lru_cache
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit,logit

HERE=Path(__file__).resolve().parent
R=HERE.parent
sys.path[:0]=[str(R/"21-long"),str(R/"23-persistence")]
import path as trajectory
from gauge_backup import station_archive
from weather import ground_rows
from fetch_weather import request,require

G=trajectory.g
HORIZONS=(5,10,15,30,60)
ARMS=("radar","coast","inland","inland_dry","wind_conditioned","two_stations")
SURFACE=ground_rows().copy()
WINTER=timezone(timedelta(hours=2))
# Bearing at the coastal site toward the inland site, in the meteorological wind-from convention.
BEARING=np.rad2deg(np.arctan2((34.8138-34.7588)*np.cos(np.deg2rad(32.058)),32.0073-32.058))%360

def extend():
    folder=HERE/"work/radar";folder.mkdir(parents=True,exist_ok=True)
    for a,b in (("20260118","20260131"),("20260301","20260316")):
        name=folder/f"{a}-{b}.json"
        url=f"https://ims.gov.il/en/envista_station_all_data_time_range/178&54/Rain&WS&WD/{a}0000/{b}0000/1/W/C/M/W"
        request(name,url,lambda raw:require(len(json.loads(raw)["data"]["records"])>0,"Empty station panel"))
        for r in json.loads(name.read_bytes())["data"]["records"]:
            if r["sid"] not in ("54","178"):raise ValueError("Unexpected station")
            key=r["sid"]+"/"+r["date_for_sort"]
            dest=SURFACE.setdefault(key,{})
            for col in ("Rain","WS","WD"):
                if col in r:
                    old=dest.get(col)
                    if old not in (None,"","-") and r[col] not in (None,"","-") and float(old)!=float(r[col]):raise ValueError("Conflicting station observations")
                    if r[col] not in (None,"","-"):dest[col]=r[col]

@lru_cache(maxsize=50000)
def environment(scan):
    t=G.issue_time(scan).astimezone(WINTER)-35*G.MINUTE
    end=t-timedelta(minutes=t.minute%10)
    def read(s,k,lag):
        v=SURFACE.get(s+"/"+(end-lag*G.MINUTE).strftime("%Y%m%d%H%M"),{}).get(k)
        return np.nan if v in (None,"","-") else float(v)
    inland=np.array([read("54","Rain",i) for i in (0,10,20)])
    coast=np.array([read("178","Rain",i) for i in (0,10,20)])
    wd=read("178","WD",0);ws=read("178","WS",0)
    if not np.isfinite(np.r_[coast,inland,wd,ws]).all():return None
    if min(*coast,*inland,ws)<0 or not 0<=wd<=360:raise ValueError("Invalid station reading")
    directional=max(0.,float(np.cos(np.deg2rad(wd-BEARING))))*min(1.,ws/4)
    return (float(np.log1p(coast.sum())),float(np.log1p(inland.sum())),directional)

def design(rows):
    env=[environment(r["scan"]) for r in rows]
    known=np.array([v is not None for v in env])
    coast,land,wind=np.array([v if v is not None else (0.,0.,0.) for v in env]).T
    dry=(coast==0)*known
    return dict(radar=np.zeros((len(rows),1)),coast=coast[:,None],inland=land[:,None],inland_dry=(land*dry)[:,None],
                wind_conditioned=(land*dry*wind)[:,None],two_stations=np.column_stack((coast,land*dry,land*dry*wind))),known,dry

def panel(rows,h):
    x,known,dry=design(rows)
    return rows,G.base(rows,"reference" if h==60 else "finalist"),x,known,dry

def fit(rows,p,x):
    y=np.array([r["y"] for r in rows]);w=np.array([r["w"] for r in rows],float);w/=w.sum()
    def loss(b):
        q=expit(logit(p)+x@b);d=q-y
        return w@(d*d)+.0001*(b@b),x.T@(2*w*d*q*(1-q))+.0002*b
    opt=minimize(loss,np.zeros(x.shape[1]),jac=True,bounds=[(-2.,2.)]*x.shape[1],method="L-BFGS-B",options=dict(gtol=1e-10))
    if not opt.success:raise ValueError(opt.message)
    return opt.x.tolist()

def score(pan,h,obs,m):
    rows,p,x,known,dry=pan
    q=expit(logit(p)+x[m["arm"]]@m["weights"])
    probs=dict(growth=G.base(rows,"finalist"),live=G.base(rows,"reference"),challenger=q)
    met=G.evaluate(rows,probs,known,obs)
    changed=np.abs(q-p)>1e-9
    wet=np.array([r["y"] for r in rows])
    met.update(changed=int(changed.sum()),changed_wet=int(wet[changed].sum()),local_dry=int(dry.sum()),wet_after_local_dry=int(wet[dry].sum()))
    return met

def main():
    extend()
    obs=G.load_minutes(R/"07-point/cache/gauge");models={}
    def sampled(split,h):return panel(trajectory.load(split,h,obs)[0],h)
    for h in HORIZONS:
        a,pa,xa,*_=sampled("train_old",h);b,pb,xb,*_=sampled("train",h)
        cv={k:G.brier(b,expit(logit(pb)+xb[k]@fit(a,pa,xa[k]))) for k in ARMS}
        arm=min(cv,key=cv.__getitem__)
        models[str(h)]=dict(arm=arm,weights=fit(a+b,np.r_[pa,pb],np.vstack((xa[arm],xb[arm]))),development=cv)
    dest=HERE/"radar-lock.json"
    if dest.exists() and json.loads(dest.read_text())!=models:raise ValueError("Changed model")
    dest.write_text(json.dumps(models,indent=2)+"\n")
    out={k:{h:score(sampled(k,h),h,obs,models[str(h)]) for h in HORIZONS} for k in ("selection","february","november")}
    denseobs=station_archive("16-forward")
    allrows={h:[] for h in HORIZONS}
    for period in ("january","february","march"):
        out["dense_"+period]={}
        with gzip.open(R/f"21-long/{period}-raw.csv.gz","rt") as f:
            raw=[r for r in csv.DictReader(f) if r["horizon"]=="30" and r.get("supported","1")=="1" and r["y"]!=""]
        for h in HORIZONS:
            rows=[]
            for r in raw:
                target=G.issue_time(r["scan"])+h*G.MINUTE
                if target not in denseobs:continue
                # Keep all verification times in their original calendar stratum.
                if target.astimezone(G.ZONE).month!={"january":1,"february":2,"march":3}[period]:continue
                if period=="march" and target.astimezone(G.ZONE).day>15:continue
                rows.append(dict(scan=r["scan"],horizon=h,w=1,y=int(denseobs[target]>0),growth=float(r[f"growth{h+10}"]),live=float(r[f"live{h+10}"])))
            out["dense_"+period][h]=score(panel(rows,h),h,denseobs,models[str(h)])
            allrows[h]+=rows
    out["dense_pooled"]={h:score(panel(rows,h),h,denseobs,models[str(h)]) for h,rows in allrows.items()}
    (HERE/"radar-scores.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")

if __name__=="__main__":main()
