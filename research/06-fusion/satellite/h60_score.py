"""Estimate the incremental value of positive H SAF rain support using fixed radar forecasts."""
import json
import numpy as np
import cv2
from PIL import Image
from study import dataset,evaluate,fold_fit,summarize,LEADS
import study
from fields import sample,LON,LAT,HERE,BANK,CACHE
from rain import WEST,EAST

FAMILIES=["local","offshore","transport","margin"]
def attach(rows,split,minute):
    stats={"available":0,"positive_region":0,"positive_local":0}
    for row in rows:
        key=row["stamp"]
        file=CACHE/(key+"-h60.png")
        grid=np.zeros_like(row["score"])
        for name in FAMILIES:row["h_"+name]=grid
        if not file.exists():continue
        stats["available"]+=1
        with Image.open(file) as img:a=np.asarray(img.convert("RGBA"))
        rain=(a[:,:,3]>0).astype(np.float32)
        if not rain.any():continue
        stats["positive_region"]+=1
        footprint=cv2.GaussianBlur(rain,(0,0),1.5)
        local=np.nan_to_num(sample(footprint,LON,LAT))
        offshore=np.nan_to_num(sample(footprint,LON-.40,LAT))
        with np.load(BANK/split/(key+".npz")) as z:
            i=LEADS.index(minute)
            factor=(60+minute)/5
            x=LON-z["vx"][i]*(EAST-WEST)/940*factor
            y=LAT+z["vy"][i]*(LAT[0,0]-LAT[-1,0])/65*factor
        transported=np.nan_to_num(sample(footprint,x,y))
        stats["positive_local"]+=int((local>.10).any())
        row["h_local"]=local
        row["h_offshore"]=offshore
        row["h_transport"]=transported
        row["h_margin"]=transported * np.maximum(0,1-np.abs(row["score"]-row["cutoff"])/.25)
    return stats
def diag_errors(errors,rows):
    by={r["stamp"]:r for r in rows}
    for e in errors:
        r=by[e["stamp"]];y,x=e["y"],e["x"]
        for f in FAMILIES:e[f]=float(r["h_"+f][y,x])
    return errors
def main():
    study.dimensions=lambda row,family:[row["h_"+family]]
    fits={}
    dv={}
    for m in LEADS:
        rows=dataset("dev",m)
        dv[m]=attach(rows,"dev",m)
        fits[m]={f:fold_fit(rows,f) for f in FAMILIES}
    eligible=[f for f,a in fits[15].items() if a["central"]>=a["basecentral"]]
    winner=max(eligible or FAMILIES,key=lambda f:fits[15][f]["oof"])
    (HERE/"h60-freeze.json").write_text(json.dumps(dict(fit=fits,coverage=dv,winner=winner),indent=2))
    out={}
    for split in ("selection","blind"):
        out[split]={}
        for m in LEADS:
            rows=dataset(split,m);coverage=attach(rows,split,m)
            for family in FAMILIES if split=="selection" else [winner]:
                d,_,e=evaluate(rows,family,fits[m][family]["weights"])
                out[split].setdefault(family,{})[m]=dict(metrics=summarize(d,split),coverage=coverage,
                        fixed_errors=sum(i["truth"]==i["new"] for i in e),new_errors=sum(i["truth"]!=i["new"] for i in e))
                if m==15:(HERE/f"h60-{split}-{family}.json").write_text(json.dumps(diag_errors(e,rows)))
    (HERE/"h60-results.json").write_text(json.dumps(out,indent=2))
    print(winner,fits[15][winner],out["selection"][winner][15],out["blind"][winner][15],flush=True)
if __name__=="__main__":main()
