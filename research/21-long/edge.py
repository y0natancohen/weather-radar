"""Measure coastal backtrace support and sensitivity to enlarging the optical-flow input crop."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import gzip
import csv
import json
import sys
import numpy as np
import cv2
from PIL import Image

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/"10-intensity"),str(HERE.parent/"11-gauge")]
import extract
import trial
from models import CENTER,HALF_INPUT
from features import PARAM,LEADS
from round2_variants import _flow,_sample,_recent_error

EXTRA=40
H=(30,60)
STATION=(int(extract.GRID[extract.X]),int(extract.GRID[extract.Y]))
OFFSET=np.arange(-16,17,dtype=np.float32)
XX,YY=np.meshgrid(OFFSET,OFFSET)
SPLITS=("train_old","train","selection","february","november")
COLUMNS=("split","scan","horizon","expanded_valid","margin","residual_margin","live","growth","large_live","large_growth")


@lru_cache(maxsize=12)
def wide(p):
    with Image.open(p) as im:
        x,y=CENTER
        r=HALF_INPUT+EXTRA
        if im.mode!="P" or im.info.get("transparency")!=0:raise ValueError(p)
        a=np.asarray(im.crop((x-r,y-r,x+r,y+r)))
        palette=np.array(im.getpalette()).reshape(-1,3)
        if np.any(np.ptp(palette[np.unique(a[a!=0])],axis=1)==0):
            return None
        return (a!=0).astype(np.uint8)


def project(masks,extra):
    size=masks[-1].shape[0]
    if not any(m.any() for m in masks):
        return {h:(min(STATION[0],STATION[1],size-1-STATION[0],size-1-STATION[1])-16+extra,
                   min(STATION[0],STATION[1],size-1-STATION[0],size-1-STATION[1])-23+extra,0.,0.) for h in H}
    latest=masks[-1].astype(np.float32)
    flow=_flow(masks[-3:])
    resid=_recent_error(masks)
    x=XX+STATION[0]+extra
    y=YY+STATION[1]+extra
    out={}
    min_path=1e6
    for step in range(1,15):
        dx,dy=(_sample(v,x,y) for v in flow)
        x-=dx
        y-=dy
        min_path=min(min_path,float(min(x.min(),y.min(),size-1-x.max(),size-1-y.max())))
        if step not in (8,14):continue
        field=_sample(latest,x,y)
        live=float(cv2.GaussianBlur(field,(0,0),2)[16,16])
        gain,width=np.interp(step,LEADS,PARAM[:,0]),np.interp(step,LEADS,PARAM[:,1])
        adv=float(_sample(resid,x[16:17,16:17],y[16:17,16:17])[0,0])
        growth=float(np.clip(cv2.GaussianBlur(field,(0,0),width)[16,16]+gain*adv*2**(-(step-1)/3),0,1))
        cx,cy=x[16,16],y[16,16]
        # Include Gaussian radius 12, previous flow <=10 pixels and interpolation halo.
        residual_margin=float(min(cx,cy,size-1-cx,size-1-cy)-23)
        out[step*5-10]=(min_path,residual_margin,live,growth)
    return out


def one(args):
    split,scan,paths=args
    cv2.setNumThreads(1)
    orig=project([extract.read(p)[0] for p in paths],0)
    large=[wide(p) for p in paths]
    ok=all(m is not None for m in large)
    extended=project(large,EXTRA) if ok else orig
    return [(split,scan,h,int(ok),*orig[h],*extended[h][2:]) for h in H]


def collect():
    dirs=(*extract.RADAR_FOLDERS,*extract.ENRICHED,extract.POINT/"cache/radar")
    files=extract.index_images(dirs)
    target=HERE/"work/edge.csv.gz"
    if not target.exists():
        jobs=[(split,s,[files[t] for t in extract.input_stamps(s)]) for split in SPLITS
              for s in json.loads((extract.POINT/f"{split}-supported.json").read_text())]
        temp=HERE/"work/edge.part.gz"
        with ProcessPoolExecutor(4) as pool,gzip.open(temp,"wt",newline="") as stream:
            writer=csv.writer(stream)
            writer.writerow(COLUMNS)
            for rows in pool.map(one,jobs,chunksize=16): writer.writerows(rows)
        temp.replace(target)
    with gzip.open(target,"rt") as f:return {(r["split"],r["scan"],int(r["horizon"])):r for r in csv.DictReader(f)}


def residual_edge_mass(scan,h,files):
    masks=[extract.read(files[k])[0] for k in extract.input_stamps(scan)]
    yy,xx=np.indices(masks[-1].shape,dtype=np.float32)
    prior=_flow(masks[:-1])
    unknown=1.-_sample(np.ones_like(xx),xx-prior[0],yy-prior[1])
    unknown=cv2.GaussianBlur(unknown,(0,0),3.)
    flow=_flow(masks[-3:])
    x=np.array([[STATION[0]]],dtype=np.float32)
    y=np.array([[STATION[1]]],dtype=np.float32)
    for _ in range((h+10)//5):
        dx,dy=(_sample(v,x,y) for v in flow)
        x-=dx
        y-=dy
    return float(_sample(unknown,x,y)[0,0])


def run():
    data=collect();obs=trial.load_minutes(extract.POINT/"cache/gauge")
    panels={}
    for split in SPLITS:
        weights=json.loads((extract.POINT/f"{split}-design.json").read_text())["weights"]
        with gzip.open(extract.POINT/f"{split}-features.csv.gz","rt") as src:
            rows=[]
            for item in csv.DictReader(src):
                h=int(item["scan_lead"])-10
                if h not in H:continue
                scan=item["scan"]
                target=trial.issue_time(scan)+h*trial.MINUTE
                rows.append(dict(scan=scan,horizon=h,w=weights[scan],growth=float(item["growth"]),
                                 live=float(item["live"]),y=int(obs[target]>0)))
        for h in H:
            part=[r for r in rows if r["horizon"]==h]
            ff=[data[split,r["scan"],h] for r in part]
            for k in ("live","growth"):np.testing.assert_allclose([float(v[k]) for v in ff],[r[k] for r in part],atol=2e-7)
            large=[dict(r,live=float(f["large_live"]),growth=float(f["large_growth"])) for r,f in zip(part,ff,strict=True)]
            base=trial.base(part,"reference" if h==60 else "finalist")
            alt=trial.base(large,"reference" if h==60 else "finalist")
            panels[split,h]=(part,ff,base,alt)
    locks={}
    for h in H:
        def estimate(names):
            a=b=0.
            for split in names:
                rows,_,p,q=panels[split,h]
                w=np.array([r["w"] for r in rows]); y=np.array([r["y"] for r in rows])
                a+=(w*(q-p))@(y-p)
                b+=w@((q-p)**2)
            return float(np.clip(a/b,0,1)) if b else 0.
        weight=estimate(["train_old"])
        rows,_,p,q=panels["train",h]
        enabled=trial.brier(rows,p+weight*(q-p))<trial.brier(rows,p)
        locks[str(h)]=dict(weight=estimate(["train_old","train"]) if enabled else 0.,
                           dev_weight=weight,dev_base=trial.brier(rows,p),dev_blend=trial.brier(rows,p+weight*(q-p)))
    path=HERE/"edge-lock.json"
    if path.exists() and json.loads(path.read_text())!=locks:raise ValueError("Changed lock")
    path.write_text(json.dumps(locks,indent=2)+"\n")
    radius=16
    border=min(STATION[0],STATION[1],2*HALF_INPUT-1-STATION[0],2*HALF_INPUT-1-STATION[1])
    result={"geometry":dict(station_xy=STATION,crop_width=2*HALF_INPUT,expanded_width=2*(HALF_INPUT+EXTRA),
            gaussian_radius=radius,velocity_component_cap=10,minimum_mask_margins={
                str(h):int(border-radius-10*((h+10)//5)) for h in H})}
    files=extract.index_images((*extract.RADAR_FOLDERS,*extract.ENRICHED,extract.POINT/"cache/radar"))
    for (split,h),(rows,ff,p,q) in panels.items():
        ps=p+locks[str(h)]["weight"]*(q-p)
        y=np.array([r["y"] for r in rows]); z=np.array([float(f["margin"]) for f in ff]); u=np.array([float(f["residual_margin"]) for f in ff])
        scores=trial.evaluate(rows,dict(growth=trial.base(rows,"finalist"),live=trial.base(rows,"reference"),challenger=ps),np.ones(len(y),bool),obs)
        scores["expanded_only"]=trial.evaluate(rows,dict(growth=trial.base(rows,"finalist"),live=trial.base(rows,"reference"),challenger=q),np.ones(len(y),bool),obs)
        worst=np.argsort(-((p-y)**2))[:10]
        scores["audit"]=dict(min_mask_margin=float(z.min()),min_residual_bound=float(u.min()),
                            outside_mask=int(sum(z<0)),outside_residual_bound=int(sum(u<0)),expanded_supported=sum(int(f["expanded_valid"]) for f in ff),
                            changed_by_point=int(sum(abs(q-p)>=.01)),expanded_only_brier=trial.brier(rows,q),
                            worst10_min_mask=float(z[worst].min()),worst10_min_residual=float(u[worst].min()),
                            wet_min_mask=float(z[y==1].min()),dry_min_mask=float(z[y==0].min()))
        hits=[(r["scan"],residual_edge_mass(r["scan"],h,files)) for r,zz in zip(rows,u,strict=True) if zz<=0]
        scores["audit"]["residual_outside_weights"]=dict(hits)
        result.setdefault(split,{})[str(h)]=scores
    (HERE/"edge.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")

if __name__=="__main__":run()
