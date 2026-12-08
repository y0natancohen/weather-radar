"""Separate local echo persistence, transport and growth at +15 minutes."""
import csv
import gzip
import fcntl
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.optimize import lsq_linear

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/"10-intensity"),str(HERE.parent/"21-long")]
import extract
from neighborhood import load,g
from features import PARAM,LEADS
from round2_variants import _recent_error

SPLITS=("train_old","train","selection","february","november")
STEP=5
GAIN,WIDTH,_=[np.interp(STEP,LEADS,v) for v in PARAM.T]
GX,GY=int(extract.GRID[extract.X]),int(extract.GRID[extract.Y])
RADIUS=20
XY=np.meshgrid(GX+np.arange(-RADIUS,RADIUS+1,dtype=np.float32),
               GY+np.arange(-RADIUS,RADIUS+1,dtype=np.float32))
COLUMNS=("moving","still_moving","moving_still","still","raw","persistence","advantage")

def center_blur(a,sigma):
    return float(cv2.GaussianBlur(a,(0,0),sigma)[RADIUS,RADIUS])

def one(job):
    split,scan,paths=job
    cv2.setNumThreads(1)
    masks=[extract.read(p)[0].astype(np.float32) for p in paths]
    # Five five-minute steps are clipped at ten pixels per axis. The margin also
    # covers the blur stencil, residual smoothing and the one-step prior backtrace.
    if not any(m[GY-110:GY+111,GX-110:GX+111].any() for m in masks[-2:]):
        return (split,scan,*([0.]*len(COLUMNS)))
    flow=extract._flow(masks[-3:])
    moving_residual=_recent_error(masks)
    still_residual=cv2.GaussianBlur(masks[-1]-masks[-2],(0,0),3.)
    x,y=[u.copy() for u in XY]
    for _ in range(STEP):
        dx,dy=[extract._sample(v,x,y) for v in flow]
        x-=dx;y-=dy
    def scores(xx,yy):
        now=extract._sample(masks[-1],xx,yy)
        core=center_blur(now,WIDTH)
        scale=GAIN*2**(-(STEP-1)/3)
        return [float(np.clip(core+scale*extract._sample(res,xx,yy)[RADIUS,RADIUS],0,1))
                for res in (moving_residual,still_residual)]
    moving,moving_still=scores(x,y)
    still_moving,still=scores(*XY)
    raw=center_blur(extract._sample(masks[-1],*XY),2.)
    patches=[m[GY-8:GY+9,GX-8:GX+9] for m in masks]
    persistence=np.minimum.reduce(patches).mean()
    # The last transition tests how well each motion assumption explained the newest *observed* scan.
    persistence_error=np.abs(still_residual[GY-8:GY+9,GX-8:GX+9]).mean()
    latest_patch=patches[-1]
    predicted_patch=latest_patch-moving_residual[GY-8:GY+9,GX-8:GX+9]
    motion_error=np.abs(latest_patch-predicted_patch).mean()
    return split,scan,moving,still_moving,moving_still,still,raw,float(persistence),float(motion_error-persistence_error)

def collect():
    (HERE/"work").mkdir(exist_ok=True)
    dest=HERE/"local-features.csv.gz"
    if not dest.exists():
        files=extract.index_images((*extract.RADAR_FOLDERS,*extract.ENRICHED,extract.POINT/"cache/radar"))
        jobs=[(s,k,[files[t] for t in extract.input_stamps(k)]) for s in SPLITS
              for k in json.loads((extract.POINT/f"{s}-supported.json").read_text())]
        tmp=HERE/"work/local.part.gz"
        with ProcessPoolExecutor(5) as pool,gzip.open(tmp,"wt",newline="") as stream:
            writer=csv.writer(stream);writer.writerow(("split","scan",*COLUMNS))
            writer.writerows(pool.map(one,jobs,chunksize=16))
        tmp.replace(dest)
    with gzip.open(dest,"rt") as stream:
        return {(r["split"],r["scan"]):r for r in csv.DictReader(stream)}

def prepare(rows,fields):
    p=g.base(rows,"finalist")
    data={k:np.array([float(r[k]) for r in fields]) for k in COLUMNS}
    np.testing.assert_allclose(data["moving"],[r["growth"] for r in rows],atol=2e-6,rtol=0)
    prob={k:g.base([dict(r,growth=v) for r,v in zip(rows,data[k],strict=True)],"finalist")
          for k in ("still","still_moving","moving_still")}
    prob["raw"]=g.base([dict(r,live=v) for r,v in zip(rows,data["raw"],strict=True)],"reference")
    return rows,p,prob,data

def design(panel):
    rows,p,prob,data=panel
    result={"unchanged":np.zeros((len(p),1))}
    # Complementary gates keep all fitted mixtures inside the two input probabilities.
    gates={"constant":np.zeros(len(p)),"repeated":data["persistence"],"last_transition":np.clip(.5+2*data["advantage"],0,1)}
    for source in ("still","still_moving","moving_still","raw"):
        delta=prob[source]-p
        for name,gate in gates.items():
            result[source+"/"+name]=(delta[:,None] if name=="constant" else np.column_stack((delta*(1-gate),delta*gate)))
    return result

def fit(panel,x):
    rows,p,_,_=panel
    w=np.sqrt(np.array([r["w"] for r in rows],float)); w/=np.sqrt(w@w)
    y=np.array([r["y"] for r in rows])
    opt=lsq_linear(np.vstack((w[:,None]*x,np.sqrt(.00002)*np.eye(x.shape[1]))),
                   np.r_[w*(y-p),np.zeros(x.shape[1])],bounds=(0,1))
    if not opt.success:raise RuntimeError(opt.message)
    return opt.x.tolist()

def evaluate(panel,pred,obs):
    rows,p,prob,data=panel
    out=g.evaluate(rows,dict(challenger=pred,live=g.base(rows,"reference"),growth=p),np.ones(len(p),bool),obs)
    y=np.array([r["y"] for r in rows]);w=np.array([r["w"] for r in rows])
    changes=(p-y)**2-(pred-y)**2
    out["effects"]=[]
    for wet in (0,1):
        ii=np.flatnonzero(y==wet)
        if len(ii):
            for j in [ii[np.argmin(changes[ii])],ii[np.argmax(changes[ii])]]:
                target=g.issue_time(rows[j]["scan"])+15*g.MINUTE
                observed={str(i):obs.get(target+i*g.MINUTE) for i in range(-10,11)}
                out["effects"].append(dict(scan=rows[j]["scan"],target=target.astimezone(g.ZONE).isoformat(),wet=wet,
                     p=p[j],q=pred[j],persistence=data["persistence"][j],advantage=data["advantage"][j],
                     verification_minutes_around_target=observed))
    out["reliability"]=[]
    for lo,hi in zip((0,.01,.05,.2,.5),(.01,.05,.2,.5,1)):
        use=(pred>=lo)&(pred<hi)
        if use.any():
            out["reliability"].append(dict(lo=lo,hi=hi,n=int(use.sum()),pred=np.average(pred[use],weights=w[use]),observed=np.average(y[use],weights=w[use])))
    return out

def audit_gate(panel):
    rows,p,prob,data=panel
    stationary=prob["still"];delta=stationary-p
    w=np.array([r["w"] for r in rows]);y=np.array([r["y"] for r in rows])
    gate=np.clip(.5+2*data["advantage"],0,1)
    audit=[]
    for low,high in ((0,.35),(.35,.5),(.5,.65),(.65,1.0001)):
        mask=(gate>=low)&(gate<high)&(np.abs(delta)>=.01)
        if not mask.any():continue
        weights=w[mask];diff=delta[mask]
        beta=float(np.clip(np.average(diff*(y[mask]-p[mask]),weights=weights)/np.average(diff**2,weights=weights),0,1))
        audit.append(dict(gate_low=low,gate_high=min(1.,high),n=int(mask.sum()),wet=int(y[mask].sum()),
                         hindsight_minimum_brier_weight=beta,mean_gate=float(np.average(gate[mask],weights=weights))))
    return audit


def save_scores(updates):
    dest=HERE/"local-scores.json"
    with (HERE/"work/local-scores.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        current=json.loads(dest.read_text()) if dest.exists() else {}
        current.update(updates)
        tmp=HERE/"work/local-scores.part"
        tmp.write_text(json.dumps(current,indent=2,allow_nan=False)+"\n")
        tmp.replace(dest)
    return current


def main():
    f=collect();obs=g.load_minutes(extract.POINT/"cache/gauge")
    def panel(s):
        rows=load(s,15,obs)
        return prepare(rows,[f[s,r["scan"]] for r in rows])
    a,b=[panel(s) for s in SPLITS[:2]]
    xa,xb=design(a),design(b)
    coef={k:fit(a,x) for k,x in xa.items()}
    cv={k:g.brier(b[0],b[1]+x@coef[k]) for k,x in xb.items()}
    winner=min(cv,key=cv.__getitem__)
    joint_rows=a[0]+b[0];joint_p=np.r_[a[1],b[1]]
    betas=fit((joint_rows,joint_p,None,None),np.vstack((xa[winner],xb[winner])))
    model=dict(winner=winner,coefficients=betas,development=cv,old_weights=coef)
    lock=HERE/"local-lock.json"
    if lock.exists() and json.loads(lock.read_text())!=model:raise ValueError("Frozen fit changed")
    lock.write_text(json.dumps(model,indent=2)+"\n")
    out={}
    seasonal=[]
    for s in SPLITS[2:]:
        panel_s=panel(s);rows,p,prob,_=panel_s
        q=p+design(panel_s)[winner]@betas
        out[s]={"model":evaluate(panel_s,q,obs),"gate_audit":audit_gate(panel_s)}
        out[s]["controls"]={k:evaluate(panel_s,v,obs) for k,v in dict(moving=p,**prob).items()}
        if s in ("february","november"):
            from datetime import date
            lo,hi={"february":(date(2026,2,1),date(2026,3,1)),"november":(date(2026,11,23),date(2026,12,7))}[s]
            day=[((g.issue_time(r["scan"])+15*g.MINUTE).astimezone(g.ZONE).date()-lo).days//2 for r in rows]
            ids=np.array(day); w=np.array([r["w"] for r in rows]);y=np.array([r["y"] for r in rows])
            block=np.zeros((((hi-lo).days+1)//2,4))
            np.add.at(block,ids,np.column_stack((w,w*(p-y)**2,w*(g.base(rows,"reference")-y)**2,w*(q-y)**2)))
            seasonal.append(block)
    gains=g.gain_intervals(seasonal); sums=sum(b.sum(axis=0) for b in seasonal)
    out["sampled_pooled"]=dict(n=sum(out[s]["model"]["n"] for s in ("february","november")),
                                scores={k:dict(brier=sums[i]/sums[0]) for k,i in (("growth",1),("live",2),("challenger",3))},
                                gain_vs_growth=gains["reference"],gain_vs_live=gains["climatology"])
    inland_file=HERE/"work/inland.json"
    if inland_file.exists():out["inland"]=json.loads(inland_file.read_text())
    directional_file=HERE/"work/directional.json"
    if directional_file.exists():out["directional"]=json.loads(directional_file.read_text())
    save_scores(out)



def dense(period):
    model=json.loads((HERE/"local-lock.json").read_text())
    prev=HERE.parent/"21-long"
    with gzip.open(prev/f"{period}-raw.csv.gz","rt") as f:
        raw=[r for r in csv.DictReader(f) if r["horizon"]=="30" and r.get("supported","1")=="1" and r["y"]!=""]
    source={"winter":"15-census","january":"16-forward","february":"07-point","march":"16-forward"}[period]
    folder=HERE.parent/source/"cache"
    obs=g.load_minutes(cache=((HERE.parent/"13-winter/cache") if period=="winter" else folder)/"gauge")
    tmp=HERE/"work"/f"{period}.tmp.gz"
    cache=HERE/"work"/f"{period}.csv.gz"
    if not cache.exists():
        inputs={r["scan"]:extract.input_stamps(r["scan"]) for r in raw}
        if period=="february":
            cache_dir=HERE.parent/"20-revisions/work/feb-cache"
            seed=json.loads((cache_dir/"seed.json").read_text())
            paths={k:Path(v) for k,v in seed["paths"].items()}
            paths.update({f.stem:f for f in cache_dir.glob("*.png")})
            extra={t for ts in inputs.values() for t in ts}-paths.keys()
            if extra:
                paths.update(extract.index_images((*extract.RADAR_FOLDERS,*extract.ENRICHED,extract.POINT/"cache/radar")))
        else:
            paths={t:folder/"radar"/(t+".png") for ts in inputs.values() for t in ts}
        jobs=[(period,scan,[paths[t] for t in ts]) for scan,ts in inputs.items()]
        with ProcessPoolExecutor(5) as pool,gzip.open(tmp,"wt",newline="") as stream:
            writer=csv.writer(stream);writer.writerow(("split","scan",*COLUMNS))
            writer.writerows(pool.map(one,jobs,chunksize=32))
        tmp.replace(cache)
    with gzip.open(cache,"rt") as stream:fields={r["scan"]:r for r in csv.DictReader(stream)}
    rows=[]
    for rawrow in raw:
        s=rawrow["scan"]
        t=g.issue_time(s)+15*g.MINUTE
        if t in obs:rows.append(dict(scan=s,horizon=15,w=1.,y=int(obs[t]>0),live=float(rawrow["live25"]),growth=float(rawrow["growth25"])))
    panel=prepare(rows,[fields[r["scan"]] for r in rows])
    q=panel[1]+design(panel)[model["winner"]]@model["coefficients"]
    scores=evaluate(panel,q,obs)
    yy=np.array([r["y"] for r in rows])
    dates=[(g.issue_time(r["scan"])+15*g.MINUTE).astimezone(g.ZONE).date() for r in rows]
    first_day=min(dates)
    ids=np.array([(d-first_day).days//2 for d in dates])
    blocks=np.zeros((ids.max()+1,4))
    np.add.at(blocks,ids,np.column_stack((np.ones(len(q)),(yy-panel[1])**2,(yy-g.base(rows,"reference"))**2,(yy-q)**2)))
    scores["blocks"]=blocks.tolist()
    return scores


def dense_main(periods):
    dest=HERE/"local-scores.json"
    out=json.loads(dest.read_text())
    for period in periods:
        result=dense(period)
        out=save_scores({"dense_"+period:result})
        print(period,result["gain_vs_growth"],flush=True)
    if all("dense_"+k in out for k in ("january","february","march")):
        p=[out["dense_"+k] for k in ("january","february","march")]
        blocks=[np.array(m["blocks"]) for m in p]
        gains=g.gain_intervals(blocks)
        tot=sum(a.sum(axis=0) for a in blocks)
        out["dense_forward"]=dict(n=int(tot[0]),wet=sum(m["wet"] for m in p),scores={k:dict(brier=float(tot[i]/tot[0])) for k,i in (("growth",1),("live",2),("challenger",3))},
                               gain_vs_growth=gains["reference"],gain_vs_live=gains["climatology"])
        save_scores({"dense_forward":out["dense_forward"]})

def live():
    from hashlib import sha256
    model=json.loads((HERE/"local-lock.json").read_text())
    folder=HERE.parent/"16-forward"
    evaluated=[]
    for ver_file in sorted((folder/"shadow-verification").glob("*.json")):
        labels=json.loads(ver_file.read_text())["labels"]
        if "15" not in labels:continue
        receipt=json.loads((folder/"shadow"/ver_file.name).read_text())
        if receipt["status"]!="recorded before issue":raise ValueError("Missing pre-issue record")
        scan=receipt["scan"]
        paths=[folder/"cache/shadow"/ver_file.stem/(k+".png") for k in extract.input_stamps(scan)]
        for path in paths:
            if sha256(path.read_bytes()).hexdigest()!=receipt["receipts"][path.stem]["sha256"]:raise ValueError(path)
        _,_,*values=one(("live",scan,paths))
        f=dict(zip(COLUMNS,values,strict=True))
        row=dict(scan=scan,horizon=15,w=1,y=int(labels["15"]["mm"]>0),growth=f["moving"])
        panel=prepare([row],[f])
        pred=float((panel[1]+design(panel)[model["winner"]]@model["coefficients"])[0])
        original=float(panel[1][0])
        if abs(original-receipt["predictions"]["15"]["growth"])>1e-7:raise ValueError(scan)
        evaluated.append(dict(issue=receipt["issue"],target=labels["15"]["target"],observed_mm=labels["15"]["mm"],growth=original,challenger=pred))
    metrics={k:float(np.mean([(r[k]-int(r["observed_mm"]>0))**2 for r in evaluated])) for k in ("growth","challenger")}
    save_scores({"live_replay":dict(n=len(evaluated),wet=sum(r["observed_mm"]>0 for r in evaluated),brier=metrics,cases=evaluated)})


def set_station(x,y):
    global GX,GY,XY
    GX,GY=int(extract.GRID[x]),int(extract.GRID[y])
    offset=np.arange(-RADIUS,RADIUS+1,dtype=np.float32)
    XY=np.meshgrid(GX+offset,GY+offset)


def inland_replay():
    from datetime import date
    sys.modules.pop("judge",None)
    sys.path.insert(0,str(extract.POINT))
    import second_station as station
    obs=station.inland_observations(station.SPLITS)
    model=json.loads((HERE/"local-lock.json").read_text())
    files=extract.index_images((*extract.RADAR_FOLDERS,*extract.ENRICHED,extract.POINT/"cache/radar"))
    parts=[];result={}
    for split in station.SPLITS:
        weights=json.loads((extract.POINT/f"{split}-design.json").read_text())["weights"]
        raw=json.loads((station.CACHE/f"{split}-radar.json").read_text())
        jobs=[(split,k,[files[t] for t in extract.input_stamps(k)]) for k in sorted(raw)]
        with ProcessPoolExecutor(3,initializer=set_station,initargs=(station.X,station.Y)) as pool:
            fields={scan:dict(zip(COLUMNS,v,strict=True)) for _,scan,*v in pool.map(one,jobs,chunksize=16)}
        rows=[]
        for k in sorted(raw):
            t=g.issue_time(k)+15*g.MINUTE
            if t not in obs:continue
            live,gr=raw[k][list(station.LEADS).index(25)]
            rows.append(dict(scan=k,horizon=15,w=weights[k],y=int(obs[t]>0),growth=gr,live=live))
        panel=prepare(rows,[fields[r["scan"]] for r in rows])
        q=panel[1]+design(panel)[model["winner"]]@model["coefficients"]
        result[split]=evaluate(panel,q,obs)
        lo,hi=map(date.fromisoformat,station.PERIODS[split]);b=np.zeros((((hi-lo).days+1)//2,4))
        y=np.array([r["y"] for r in rows]);w=np.array([r["w"] for r in rows])
        ids=[((g.issue_time(r["scan"])+15*g.MINUTE).astimezone(g.ZONE).date()-lo).days//2 for r in rows]
        np.add.at(b,ids,np.column_stack((w,w*(panel[1]-y)**2,w*(g.base(rows,"reference")-y)**2,w*(q-y)**2)))
        parts.append(b)
    gains=g.gain_intervals(parts);v=sum(b.sum(axis=0) for b in parts)
    result["pooled"]=dict(n=sum(result[k]["n"] for k in station.SPLITS),wet=sum(result[k]["wet"] for k in station.SPLITS),
                          scores={k:dict(brier=v[i]/v[0]) for k,i in (("growth",1),("live",2),("challenger",3))},
                          gain_vs_growth=gains["reference"],gain_vs_live=gains["climatology"])
    (HERE/"work/inland.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


def directional():
    old=json.loads((HERE/"local-lock.json").read_text())["winner"]
    obs=g.load_minutes(extract.POINT/"cache/gauge")
    fields=collect()
    def split(s):
        rows=load(s,15,obs)
        return prepare(rows,[fields[s,r["scan"]] for r in rows])
    def designs(panel):
        x=design(panel)[old]
        up=np.maximum(0,x);down=np.minimum(0,x)
        return dict(unchanged=np.zeros((len(x),1)),raise_only=up,lower_only=down,separate=np.column_stack((up,down)))
    a,b=split("train_old"),split("train")
    xa,xb=designs(a),designs(b)
    cv={k:g.brier(b[0],b[1]+xb[k]@fit(a,x)) for k,x in xa.items()}
    winner=min(cv,key=cv.__getitem__)
    joint=(a[0]+b[0],np.r_[a[1],b[1]],None,None)
    coef=fit(joint,np.vstack((xa[winner],xb[winner])))
    lock=dict(winner=winner,base_arm=old,coefficients=coef,development=cv)
    file=HERE/"work/directional-lock.json"
    if file.exists() and json.loads(file.read_text())!=lock:raise ValueError("Changed directional lock")
    file.write_text(json.dumps(lock,indent=2)+"\n")
    result={};blocks=[]
    for name in SPLITS[2:]:
        panel=split(name);q=panel[1]+designs(panel)[winner]@coef
        result[name]=evaluate(panel,q,obs)
    for name in ("january","february","march","winter"):
        dest=HERE/f"work/{name}.csv.gz"
        if not dest.exists():continue
        source={"winter":"13-winter","january":"16-forward","february":"07-point","march":"16-forward"}[name]
        weather=g.load_minutes(cache=HERE.parent/source/"cache/gauge")
        with gzip.open(dest,"rt") as stream:features={r["scan"]:r for r in csv.DictReader(stream)}
        with gzip.open(HERE.parent/f"21-long/{name}-raw.csv.gz","rt") as stream:
            raw=[r for r in csv.DictReader(stream) if r["horizon"]=="30" and r["scan"] in features]
        rows=[]
        for r in raw:
            t=g.issue_time(r["scan"])+15*g.MINUTE
            if t in weather:rows.append(dict(scan=r["scan"],horizon=15,w=1.,y=int(weather[t]>0),live=float(r["live25"]),growth=float(r["growth25"])))
        panel=prepare(rows,[features[r["scan"]] for r in rows])
        q=panel[1]+designs(panel)[winner]@coef
        result["dense_"+name]=evaluate(panel,q,weather)
        if name!="winter":
            days=[(g.issue_time(r["scan"])+15*g.MINUTE).astimezone(g.ZONE).date() for r in rows]
            lo=min(days);idx=np.array([(d-lo).days//2 for d in days]);Y=np.array([r["y"] for r in rows])
            sums=np.zeros((idx.max()+1,4))
            np.add.at(sums,idx,np.column_stack((np.ones(len(q)),(panel[1]-Y)**2,(g.base(rows,"reference")-Y)**2,(q-Y)**2)))
            blocks.append(sums)
    if len(blocks)==3:
        gains=g.gain_intervals(blocks);total=sum(b.sum(axis=0) for b in blocks)
        result["dense_forward"]=dict(n=int(total[0]),scores={k:dict(brier=total[i]/total[0]) for k,i in (("growth",1),("live",2),("challenger",3))},
                                     gain_vs_growth=gains["reference"],gain_vs_live=gains["climatology"])
    (HERE/"work/directional.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    if sys.argv[1:]==["directional"]:directional()
    elif sys.argv[1:]==["inland"]:inland_replay()
    elif sys.argv[1:]==["live"]:live()
    elif len(sys.argv)>1:dense_main(sys.argv[1:])
    else:main()
