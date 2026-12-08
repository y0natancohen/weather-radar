"""Render a new false alarm and a new miss per confirmation period."""
import csv,gzip,json
from collections import defaultdict
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from bank import HERE,DIRS
from confirm import fields,read_z
from multi_model import shifts,read_tables

def fnt(sz,bold=False):
    p="/System/Library/Fonts/Supplemental/Arial"+(" Bold" if bold else "")+".ttf"
    return ImageFont.truetype(p,sz)
def tile(arr,x,y,size=19):
    h=size//2
    pad=np.pad(arr,h,mode="edge")
    val=pad[y:y+size,x:x+size].astype(float)
    if val.max()>1:raise ValueError("Expected bounded radar panel")
    col=np.array([245,247,244])[None,None,:]*(1-val[:,:,None])+np.array([29,90,144])[None,None,:]*val[:,:,None]
    im=Image.fromarray(col.astype("uint8")).resize((size*4,size*4),resample=Image.Resampling.NEAREST)
    d=ImageDraw.Draw(im);d.rectangle((h*4-1,h*4-1,h*4+4,h*4+4),outline="#ec6a22",width=2)
    return im
def main():
    image=Image.new("RGB",(1060,665),"white");d=ImageDraw.Draw(image)
    d.text((20,12),"Where external weather data changed a rain alert",font=fnt(26,True),fill="#193349")
    d.text((20,52),"Same pixel across time (orange outline)  •  Blue = observed echo or stronger forecast score",font=fnt(15),fill="#334b5b")
    cols=["−15","−10","−5","Issue","+5","+10","Radar-only","Fusion","+15 truth","+30"]
    x0=135
    for j,name in enumerate(cols):d.text((x0+90*j,96),name,font=fnt(13,True),fill="#193349")
    lock=json.loads((HERE/"lock.json").read_text())["model"]
    if lock["kind"]!="rules":raise ValueError("This atlas expects the frozen additive finalist")
    previous_days=set(); plotrow=0
    for split in ("fresh","second_core"):
        cases=json.loads((HERE/(split+"-cases.json")).read_text())
        changes=defaultdict(list)
        with gzip.open(HERE/(split+"-changed-pixels.csv.gz"),"rt") as f:
            for r in csv.DictReader(f):
                if r["lead"]=="15" and 25<=int(r["row"])<41 and 25<=int(r["column"])<41:
                    changes[(r["origin"],r["change"])].append(r)
        for cat in ("new_false_alarm","new_miss"):
            options=[(len(v),k,v) for k,v in changes.items() if k[1]==cat and k[0][:8] not in previous_days]
            if not options:continue
            n,(t,_),chunk=max(options,key=lambda row:(row[0],row[1]))
            pixel=chunk[len(chunk)//2];y,x=int(pixel["row"]),int(pixel["column"])
            previous_days.add(t[:8]);a=read_z(split,t)
            case=next(c for c in cases if c["origin"]==t)
            e={k:np.array([v if v is not None else np.nan]) for k,v in case["features"].items()}
            adj=shifts(lock["research"],e,1)[0]
            pred=np.clip(fields(a,2,t)[lock["research"]["arch"]]-.005*adj,0,1)
            data=[*a["past"],a["truth"][0],a["truth"][1],a["combined"][2],pred,a["truth"][2],a["truth"][3]]
            ypos=128+plotrow*128;plotrow+=1
            d.text((16,ypos+8),t[:4]+"-"+t[4:6]+"-"+t[6:8],font=fnt(14,True),fill="#193349")
            d.text((16,ypos+30),t[8:10]+":"+t[10:]+" local",font=fnt(13),fill="#334b5b")
            for j,panel in enumerate(data):image.paste(tile(panel,x,y),(x0+j*90,ypos))
            d.text((x0,ypos+80),f"{cat.replace('_',' ').title()}  •  {n} central pixels of this type in the scan  •  selected pixel score {pixel['baseline_score']} → {pixel['candidate_score']}",font=fnt(14),fill="#374655")
    image.save(HERE/"error-atlas.png")
if __name__=="__main__":main()
