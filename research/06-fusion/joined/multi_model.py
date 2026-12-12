"""Train small environmental corrections with blocked development validation."""
import csv,json,sys
from datetime import datetime,timedelta
from pathlib import Path
import numpy as np
from bank import HERE,ARCH,CACHE,OFFSETS

RUN=HERE.parent
GROUPS=("nwp_rain","nwp_atmos","gauge","wind_pressure","metar","sounding","satellite","lightning","interaction")
def read_tables():
    nwp=json.loads((RUN/"nwp/features.json").read_text())
    surf=json.loads((RUN/"surface/surface-features.json").read_text()) if (RUN/"surface/surface-features.json").exists() else {}
    def read(p,k):
        if not p.exists(): return {}
        with p.open() as f: return {r[k]:r for r in csv.DictReader(f)}
    sp=RUN/"surface/season-surface-features.json"
    if sp.exists():surf.update(json.loads(sp.read_text()))
    air=read(RUN/"air/signals.csv","origin")|read(RUN/"air/signals-second.csv","origin")
    sat=read(RUN/"satellite/features.csv","stamp")|read(RUN/"satellite/season.csv","stamp")
    return nwp,surf,air,sat

def get(d,k):
    try:return float(d[k])
    except (KeyError,ValueError,TypeError):return np.nan

def environment(stamps,scene,tables):
    nwp,surf,air,sat=tables
    rows=[]
    for t,c in zip(stamps,scene):
        w=nwp.get(t,{}); s=surf.get(t,{}); a=air.get(t,{}); b=sat.get(t,{})
        N=lambda k:get(w,k)
        S=lambda k:get(s,k)
        A=lambda k:get(a,k)
        B=lambda k:get(b,k)
        r={}
        for place in ("land","sea"):
            r["nwp_rain/"+place]=np.tanh(2*N(place+"_precipitation")-.6)
            r["nwp_atmos/"+place+"cape"]=np.tanh((N(place+"_cape")-200)/300)
            r["nwp_atmos/"+place+"rh"]=np.tanh((N(place+"_relative_humidity_2m")-70)/15)
            r["nwp_atmos/"+place+"low"]=np.tanh((N(place+"_cloud_cover_low")-40)/30)
        r["nwp_rain/contrast"]=np.tanh(N("sea_precipitation")-N("land_precipitation"))
        r["nwp_atmos/gradient"]=np.tanh((N("sea_pressure_msl")-N("land_pressure_msl"))*2)
        r["nwp_atmos/onshore"]=np.tanh(-np.sin(np.deg2rad(N("land_wind_direction_10m")))*N("land_wind_speed_10m")/15)
        r.update({
            "gauge/coast":np.tanh(S("coast_rain30")-.25),"gauge/inland":np.tanh(S("dagan_rain30")-.25),
            "gauge/trend":np.tanh(S("coast_rain_change30")),"gauge/rh":np.tanh((S("coast_rh")-75)/15),
            "wind_pressure/pressure":np.tanh(S("pressure_trend60")/.8),"wind_pressure/gust":np.tanh(S("coast_ws_change30")/3),
            "wind_pressure/onshore":np.tanh(-np.sin(np.deg2rad(S("coast_wd")))*S("coast_ws")/6),
            "metar/rain":2*A("metar_wet")-1,"metar/ceiling":2*A("metar_low_ceiling")-1,"metar/thunder":A("metar_thunder"),"metar/moisture":np.tanh((A("metar_rh")-75)/15),
            "metar/pressure":np.tanh(A("metar_pressure_change3h")/2),"metar/u":np.tanh(A("metar_u")/7),
            "sounding/shear":np.tanh((A("sonde_shear")-8)/5),"sounding/rh":np.tanh((A("sonde_rh850")-70)/20),
            "sounding/onshore":np.tanh(A("sonde_u850")/8),
            "satellite/mostly_cloudy":np.tanh((B("ir_local")-.5)*4),
            "satellite/offshore_contrast":np.tanh((B("ir_west")-B("ir_local"))*6),
            "satellite/trend":np.tanh(B("ir_trend")*8),"satellite/texture":np.tanh((B("ir_texture")-.06)*10),
            "satellite/vapour":np.tanh((B("wv_local")-.5)*4),"lightning/flash":np.tanh(B("lightning_fraction")*40),"lightning/regional":(float(B("lightning_region_fraction")>0) if np.isfinite(B("lightning_region_fraction")) else np.nan),
        })
        r["interaction/radar_nwp"]=r["nwp_rain/sea"]*np.tanh((c[0]-.08)*8)
        r["interaction/radar_gauge"]=r["gauge/coast"]*np.tanh((c[2])*12)
        r["interaction/coast_cloud"]=r["satellite/offshore_contrast"]*r["wind_pressure/onshore"]
        r["interaction/cloud_shear"]=r["satellite/trend"]*r["sounding/shear"]
        r["interaction/ground_upper_rh"]=r["metar/moisture"]*r["sounding/rh"]
        rows.append(r)
    return {k:np.array([row[k] for row in rows],float) for k in rows[0]}

def load(names,tables):
    matrices=[];scenes=[];times=[];folds=[]
    for name in names:
        with np.load(CACHE/(name+".npz")) as x:
            matrices.append(x["table"]);scenes.extend(x["scene"]);times.extend(x["stamps"].tolist())
            start=datetime.strptime(x["stamps"][0],"%Y%m%d%H%M").date()
            folds.extend([((datetime.strptime(t,"%Y%m%d%H%M").date()-start).days//7)%4 for t in x["stamps"]])
    return np.concatenate(matrices),environment(times,scenes,tables),np.array(times),np.array(folds)

def shifts(model,env,n):
    v=np.zeros(n)
    for key,k in model["rules"]:
        v+=np.nan_to_num(env[key])*k
    return np.clip(np.rint(v),-24,24).astype(int)

def tot(table,model,env,ix,lead=2):
    idx=shifts(model,env,len(table))
    return table[ix,model["arch"],lead,24+idx[ix]].sum(axis=0)
def score(c):
    hits,fp,wet=c.T
    union=fp+wet
    cz=np.divide(hits,union,out=np.zeros(3),where=union>0)
    return .6*cz[0]+.4*cz[1],cz[0]
def fit(table,env,ix,groups,architecture=0):
    model={"arch":architecture,"rules":[]}; rows=[]
    for group in groups:
        parent=score(tot(table,model,env,ix))
        best=None
        for f,x in env.items():
            if not f.startswith(group+"/") or np.isfinite(x[ix]).sum()<12:continue
            for amplitude in (2,-2,5,-5,10,-10):
                m={"arch":architecture,"rules":model["rules"]+[[f,amplitude]]}
                result=score(tot(table,m,env,ix))
                if result[1]>=parent[1] and result[0]>=parent[0]+.0005 and (best is None or result[0]>best[0]):
                    best=(result[0],m)
        if best:model=best[1]
        rows.append((group,model.copy()))
    return rows
def cv(table,env,folds,groups,arch):
    histories=[]
    for fold in range(4):
        tr=np.flatnonzero(folds!=fold); val=np.flatnonzero(folds==fold)
        runs=fit(table,env,tr,groups,arch)
        histories.append([tot(table,m,env,val) for _,m in runs])
    return [float(score(a)[0]) for a in np.sum(histories,axis=0)]

def benchmark(model,table,env):
    n=len(table);ix=np.arange(n); v=shifts(model,env,n)
    ms=[]
    for i in range(table.shape[2]):
        step=v if i in (2,3) else np.rint(v*.5).astype(int) if i==4 else np.zeros(n,int)
        ms.append(score(table[ix,model["arch"],i,24+step].sum(axis=0)))
    return np.array(ms).tolist()

def main():
    tables=read_tables()
    selection,ve,_,_=load(["selection"],tables)
    results=[]
    for augmented in (False,True):
        table,e,_,folds=load(["dev","replication"] if augmented else ["dev"],tables)
        ix=np.arange(len(table))
        # Isolated treatments and cumulative ablations complement geometry-only controls.
        for architecture,groups in [(0,[g]) for g in GROUPS]+[(a,list(GROUPS)) for a in range(len(ARCH))]:
            history=fit(table,e,ix,groups,architecture)
            oof=cv(table,e,folds,groups,architecture)
            for i,(g,m) in enumerate(history):
                results.append(dict(augmented=augmented,stage=g,path=groups[:i+1],model=m,dev_oof=oof[i],
                    dev=benchmark(m,table,e),selection=benchmark(m,selection,ve)))
        for a in range(len(ARCH)):
            m={"arch":a,"rules":[]}
            results.append(dict(augmented=augmented,stage="architecture",path=["architecture"],model=m,
                              dev_oof=benchmark(m,table,e)[2][0],dev=benchmark(m,table,e),selection=benchmark(m,selection,ve)))
    baseline=next(r for r in results if r["stage"]=="architecture" and r["model"]["arch"]==0)
    def ok(r):
        d=np.subtract(r["selection"],baseline["selection"])
        return d[2,1]>=0 and min(d[3,0],d[4,0])>=-.01 and r["dev_oof"]>=baseline["dev"][2][0] if not r["augmented"] else d[2,1]>=0 and min(d[3,0],d[4,0])>=-.01 and r["dev_oof"]>=next(x["dev_oof"] for x in results if x["augmented"] and x["stage"]=="architecture" and x["model"]["arch"]==0)
    winner=max((r for r in results if ok(r)),key=lambda r:(r["selection"][2][0],-len(r["model"]["rules"])))
    (HERE/"results.json").write_text(json.dumps(results,indent=1))
    (HERE/"best.json").write_text(json.dumps(winner,indent=2))
    print("best",winner)
if __name__=="__main__":main()
