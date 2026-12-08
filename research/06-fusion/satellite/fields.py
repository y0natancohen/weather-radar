"""Align rendered geostationary images to the IMS radar grid; retain missing pixels."""
import csv
from functools import lru_cache
import sys
import cv2
from acquire import CACHE, HERE, BANK, WEST, EAST, NORTH, SOUTH
from PIL import Image
import numpy as np
sys.path.insert(0,str(HERE.parents[1]))
from models import CENTER,CENTRAL,GRID
from evaluate import HALF_INPUT,mercator
from rain import WEST as RW,EAST as RE,SOUTH as RS,NORTH as RN

def atlas():
    x,y=np.meshgrid(GRID+0.5+ CENTER[0]-HALF_INPUT,GRID+0.5+CENTER[1]-HALF_INPUT)
    lon=RW+x*(RE-RW)/940
    lat=np.rad2deg(np.arctan(np.sinh(mercator(RN)-y*(mercator(RN)-mercator(RS))/940)))
    return lon,lat

@lru_cache(maxsize=48)
def read(stamp,name):
    p=CACHE/f"{stamp}-{name}.png"
    if not p.exists():return None
    with Image.open(p) as im:
        a=np.asarray(im.convert("RGBA"))
    if name=="li30":
        return (a[:,:,3]>0).astype(np.float32)
    vals=a[:,:,0].astype(np.float32)/255
    vals[a[:,:,3]!=255]=np.nan
    return vals

def sample(arr,lon,lat):
    if arr is None:return np.full(lon.shape,np.nan,np.float32)
    h,w=arr.shape
    return cv2.remap(arr,((lon-WEST)*w/(EAST-WEST)-.5).astype(np.float32),
                     ((NORTH-lat)*h/(NORTH-SOUTH)-.5).astype(np.float32),
                     cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=float("nan"))

LON,LAT=atlas()
def scalar(stamp):
    out={}
    for name,src in (("ir_local","ir30"),("ir_west","ir30"),("ir_prior","ir60"),("wv_local","wv45"),("lightning_fraction","li30")):
        a=read(stamp,src)
        region=sample(a,LON-(.4 if name=="ir_west" else 0),LAT)
        good=region[np.isfinite(region)]
        out[name]=float(good.mean()) if len(good) else None
        if name=="ir_local":out["ir_texture"]=float(good.std()) if len(good) else None
    li=read(stamp,"li30")
    out["lightning_region_fraction"]=float(li.mean()) if li is not None else None
    a,b=out["ir_local"],out.pop("ir_prior")
    out["ir_trend"]=a-b if a is not None and b is not None else None
    return out

@lru_cache(maxsize=48)
def clouds(stamp):
    current=read(stamp,"ir30")
    previous=read(stamp,"ir60")
    if current is None or previous is None or not (np.isfinite(current).all() and np.isfinite(previous).all()):
        return None,None,None
    # Backward displacement at each latest-image pixel locates its prior position.
    flow=cv2.calcOpticalFlowFarneback((255*current).astype(np.uint8),(255*previous).astype(np.uint8),
                                     None,.5,3,19,3,5,1.2,0)
    texture=current-cv2.GaussianBlur(current,(0,0),4)
    return current,np.clip(flow,-20,20),texture

def fields(stamp, minutes, vx,vy):
    dx,dy=(RE-RW)/940, (LAT[0,0]-LAT[-1,0])/65
    # Backtrack radar-derived velocity to the satellite timestamp independently of observations after issue.
    def shifted(layer,age):
        return sample(read(stamp,layer),LON-vx*dx*(age+minutes)/5,LAT+vy*dy*(age+minutes)/5)
    local=sample(read(stamp,"ir30"),LON,LAT)
    prior=sample(read(stamp,"ir60"),LON,LAT)
    west=sample(read(stamp,"ir30"),LON-.4,LAT)
    advected=shifted("ir30",30)
    trend=advected-shifted("ir60",60)
    water=shifted("wv45",45)
    flash=sample(read(stamp,"li30"),LON,LAT)
    latest,motion,texture=clouds(stamp)
    if motion is None:
        cloud=sample(None,LON,LAT)
    else:
        px=sample(motion[:,:,0],LON,LAT)
        py=sample(motion[:,:,1],LON,LAT)
        cloud=sample(latest,LON+px*(minutes+30)/30*(EAST-WEST)/160,LAT-py*(minutes+30)/30*(NORTH-SOUTH)/112)
    return {"cloudmotion":cloud,"texture":sample(texture,LON,LAT),"local":local,"west":west,"trend":local-prior,"upwind":advected,
            "growth":trend,"water":water,"lightning":flash}

if __name__=="__main__":
    from extra import extra
    seen=set()
    rows=[]
    for split in ("dev","selection","blind","fresh"):
        names=sorted({s for s,_ in extra()}) if split=="fresh" else sorted(p.stem for p in (BANK/split).glob("*.npz") if int(p.stem[8:10])%6==0)
        for s in names:
            if s in seen:continue
            seen.add(s)
            rows.append(dict(stamp=s,split=split,**scalar(s)))
    with (HERE/"features.csv.part").open("w") as out:
        wr=csv.DictWriter(out,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
    (HERE/"features.csv.part").replace(HERE/"features.csv")
    print(len(rows),flush=True)
