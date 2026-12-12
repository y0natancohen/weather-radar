"""Exact threshold sweeps over causal radar fields for many external covariates."""
from concurrent.futures import ProcessPoolExecutor
import json,sys
from functools import lru_cache
from pathlib import Path
import numpy as np
import cv2
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))
from models import CENTRAL,counts
from study import HOME
CACHE=HERE/"cache"
SEQ=ROOT/"05-sequence/cache"
FRESH=HERE.parent/"confirm/cache"
DIRS={"dev":SEQ/"dev","selection":SEQ/"selection","replication":SEQ/"blind",
      "fresh":FRESH/"core","notice20":FRESH/"notice20","notice25":FRESH/"notice25"}
for label in ("only15","only60"):
    DIRS[label]=FRESH/label
for label in ("core","notice20","notice25","only15","only60"):
    DIRS["second_"+label]=HERE.parent/"prospective-season/cache"/label
ARCH=("base","ensemble","sharp","advance","coast","coast_ensemble","coast_flash","flash","coast_sequence","coast_profile","coast_sequence_flash","nwp_weak_echo")
OFFSETS=np.arange(-24,25)*.005
@lru_cache(maxsize=1)
def ground():
    out=json.loads((HERE.parent/"surface/surface-features.json").read_text())
    extra=HERE.parent/"surface/season-surface-features.json"
    if extra.exists():out.update(json.loads(extra.read_text()))
    return out

@lru_cache(maxsize=2048)
def flashed(stamp):
    path=HERE.parent/"satellite/cache"/(stamp+"-li30.png")
    if not path.exists():return False
    from PIL import Image
    with Image.open(path) as img:return bool(np.any(np.asarray(img.convert("RGBA"))[:,:,3]))

@lru_cache(maxsize=1)
def nwp():
    return json.loads((HERE.parent/"nwp/features.json").read_text())

@lru_cache(maxsize=1)
def air():
    import csv
    out={}
    for f in ("signals.csv","signals-second.csv"):
        p=HERE.parent/"air"/f
        if p.exists():
            with p.open() as file:out.update({r["origin"]:r for r in csv.DictReader(file)})
    return out

def fields(z,i,stamp="",skip=()):
    p=z["combined"][i]; lead=z["minutes"][i]
    if lead<=10:return [p]*len(ARCH)
    h,w=p.shape
    yy,xx=np.indices((h,w),dtype=np.float32)
    vx=z["vx"][i];vy=z["vy"][i]
    frac=min(1.5,float(lead)/30)
    def move(d):
        return cv2.remap(p,xx-d*vx,yy-d*vy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    early,late=move(frac),move(-frac)
    ensemble=.5*p+.25*(early+late)
    coast=p
    info=ground().get(stamp,{})
    if "surface" not in skip and lead<=30 and info.get("coast_ws") is not None and info.get("coast_wd") is not None:
        sp=info["coast_ws"]*300/610
        rad=np.deg2rad(info["coast_wd"])
        dx=np.clip((-np.sin(rad)*sp-vx)*lead/5*(-.1),-4,4).astype(np.float32)
        dy=np.clip((np.cos(rad)*sp-vy)*lead/5*(-.1),-4,4).astype(np.float32)
        coast=cv2.remap(p,xx-dx,yy-dy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    flash=.04 if lead<=30 and "lightning" not in skip and flashed(stamp) else 0
    # Earlier work recovered leading edges but also added late echoes. Keep the correction small at short leads.
    cur=z["blur2"][i]; older=z["persistence"][i]
    shifted=cv2.remap(cur,xx-.5*vx,yy-.5*vy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    skin=shifted-cur
    sequence=(.12*np.clip((z["rank"][i]-4*cur)/4,-1,1)+.15*np.maximum(skin,0)
              +np.minimum(skin,0)*np.clip(4*(older-cur),0,1))
    seq_coast=np.clip(coast+sequence*np.interp(lead,[15,30,60],[.35,1,0]),0,1)
    profile=air().get(stamp,{})
    gated=coast
    if "sounding" not in skip and profile.get("sonde_u850") and profile.get("sonde_v850"):
        ux=float(profile["sonde_u850"])*300/610; uy=-float(profile["sonde_v850"])*300/610
        # Fade the surface-wind correction when radar already disagrees strongly with the overlying flow.
        confidence=1/(1+np.hypot(ux-vx,uy-vy)/5)
        gated=p+(coast-p)*confidence
    rain=nwp().get(stamp,{}).get("sea_precipitation")
    penalty=0 if rain is None or "nwp" in skip else .08*np.exp(-3*rain)*np.clip((4*cur-z["rank"][i])/4,0,1)
    return [p, ensemble,np.clip(p+.12*(z["blur1"][i]-z["blur6"][i]),0,1),
            np.clip(.8*p+.2*early,0,1),coast,.5*(coast+ensemble),np.clip(coast-flash,0,1),np.clip(p-flash,0,1),seq_coast,gated,np.clip(seq_coast-flash,0,1),np.clip(p-penalty,0,1)]

def one(job):
    split,s=job
    with np.load(DIRS[split]/(s+".npz")) as f:
        z={k:f[k] for k in ("combined","live","truth","minutes","cutoff","vx","vy","blur1","blur2","blur6","past","persistence","rank")}
    mins=z["minutes"]
    # Store counts and observed-wet totals for every cutoff; never bins or rounds the underlying forecast.
    a=np.zeros((len(ARCH),len(mins),len(OFFSETS),3,3),dtype=np.int32)
    for i,m in enumerate(mins):
        th=(z["cutoff"][i]+OFFSETS).astype(np.float32)
        for j,p in enumerate(fields(z,i,s)):
            for n,mask in enumerate((CENTRAL,~CENTRAL,HOME)):
                v=np.atleast_1d(p[mask]); y=np.atleast_1d(z["truth"][i][mask]).astype(bool)
                pos=np.sort(v[y]); neg=np.sort(v[~y])
                a[j,i,:,n,0]=len(pos)-np.searchsorted(pos,th)
                a[j,i,:,n,1]=len(neg)-np.searchsorted(neg,th)
                a[j,i,:,n,2]=len(pos)
    return a,[z["past"][-1].mean(),z["past"][-1,CENTRAL].mean(),
              z["past"][-1].mean()-z["past"][0].mean(),float(z["blur1"][0].std())]
def build(split):
    CACHE.mkdir(exist_ok=True)
    times=json.loads((DIRS[split]/"index.json").read_text())
    with ProcessPoolExecutor(4) as pool:
        rows=list(pool.map(one,[(split,t) for t in times],chunksize=4))
    np.savez_compressed(CACHE/(split+".npz"),stamps=times,table=np.stack([r[0] for r in rows]),
                        scene=np.stack([r[1] for r in rows]))
    print(split,len(times),flush=True)
if __name__=="__main__":
    for s in sys.argv[1:]:build(s)
