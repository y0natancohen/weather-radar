import json,sys,hashlib
from pathlib import Path
import numpy as np
from matplotlib.path import Path as Polygon
from scipy.ndimage import distance_transform_edt
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"joined"))
from bank import CENTRAL,HOME,DIRS,counts,ground
from confirm import dayno
from models import CENTER,GX,GY
from evaluate import HALF_INPUT,mercator
from rain import WEST,EAST,SOUTH,NORTH
from datetime import datetime
import cv2

def geography():
    source=HERE/"cache/land.json"
    geo=json.loads(source.read_text())
    lon=WEST+(GX+CENTER[0]-HALF_INPUT+.5)/940*(EAST-WEST)
    lat=np.rad2deg(np.arctan(np.sinh(mercator(NORTH)-(GY+CENTER[1]-HALF_INPUT+.5)/940*(mercator(NORTH)-mercator(SOUTH)))))
    pts=np.column_stack([lon.ravel(),lat.ravel()]);land=np.zeros(len(pts),bool)
    for feat in geo["features"]:
        polys=feat["geometry"]["coordinates"]
        if feat["geometry"]["type"]=="Polygon":polys=[polys]
        for rings in polys:
            poly=np.array(rings[0]);lo=poly.min(0);hi=poly.max(0)
            if lo[0]>lon.max() or hi[0]<lon.min() or lo[1]>lat.max() or hi[1]<lat.min():continue
            select=Polygon(poly).contains_points(pts)
            if select.any():
                for ring in rings[1:]:select &= ~Polygon(np.array(ring)).contains_points(pts)
                land |= select
    land=land.reshape(CENTRAL.shape)
    if not land[HOME] or land.all() or not land.any():raise RuntimeError("Coastline alignment failed")
    km=.61*np.where(land,distance_transform_edt(land),-distance_transform_edt(~land))
    return land,km,hashlib.sha256(source.read_bytes()).hexdigest()

def run(split,arms,land,dist):
    geo={"ref":False,"all":True,"land":land,"sea":~land,"strip3":abs(dist)<=3,"strip8":abs(dist)<=8,"onshore":land&(dist<=8)}
    zones=[CENTRAL,~CENTRAL,land,~land,abs(dist)<=3]
    cases=json.loads((DIRS[split]/"index.json").read_text())
    days=28 if split in ("dev","selection") else 42 if split.startswith("second") else 56
    arr=np.zeros((len(arms),days,len(zones),3),int)
    yy,xx=np.indices(CENTRAL.shape,dtype=np.float32)
    for stamp in cases:
        with np.load(DIRS[split]/(stamp+".npz")) as z:
            p=z["combined"][2];y=z["truth"][2].astype(bool);vx=z["vx"][2];vy=z["vy"][2]
        x=ground().get(stamp,{})
        wd,sp=x.get("coast_wd"),x.get("coast_ws");w=p
        if wd is not None and sp is not None:
            u=-np.sin(np.deg2rad(wd))*sp*300/610;v=np.cos(np.deg2rad(wd))*sp*300/610
            w=cv2.remap(p,(xx-np.clip((u-vx)*(-.30),-4,4)).astype(np.float32),(yy-np.clip((v-vy)*(-.30),-4,4)).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        day=(datetime.strptime(stamp,"%Y%m%d%H%M")-datetime(2025,11,24)).days if split=="dev" else dayno(split,stamp)
        for j,arm in enumerate(arms):
            active=geo[arm]
            if arm=="onshore" and (wd is None or not 225<=wd<=315):active=False
            pred=np.where(active,w,p)>=np.float32(.35)
            for k,zone in enumerate(zones):
                a=pred[zone];b=y[zone];arr[j,day,k]+=[(a&b).sum(),(a|b).sum(),b.sum()]
    scores={}
    for name,c in zip(arms,arr.sum(1)):
        cz=c[:,0]/np.maximum(c[:,1],1)
        scores[name]=dict(weighted=.6*cz[0]+.4*cz[1],zones=cz.tolist(),counts=c.tolist())
    return scores
def main():
    land,dist,sha=geography()
    dev=run("dev",["ref","all","land","sea","strip3","strip8","onshore"],land,dist)
    best=max((k for k in dev if k not in ("ref","all")),key=lambda k:dev[k]["weighted"])
    (HERE/"lock.json").write_text(json.dumps({"best":best,"source_sha":sha,"dev":dev},indent=1))
    rows={s:run(s,["ref","all",best],land,dist) for s in ("selection","fresh","second_core")}
    (HERE/"results.json").write_text(json.dumps(rows,indent=1))
    print(best,[(k,r[best]["weighted"]-r["all"]["weighted"]) for k,r in rows.items()])
if __name__=="__main__":main()
