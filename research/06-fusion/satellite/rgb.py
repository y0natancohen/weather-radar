import json
from datetime import datetime
from pathlib import Path
import numpy as np
from study import dataset,evaluate,fold_fit,summarize
import study
from acquire import BANK,CACHE,LAYERS,fetch,ThreadPoolExecutor
from fields import sample,LON,LAT,HERE
from PIL import Image

LAYERS.update(natural=("msg_fes:rgb_natural",45),phase=("mtg_fd:rgb_cloudphase",30))
def compute(row,family):
    src,channel=family.split("_")
    p=CACHE/(row["stamp"]+"-"+src+".png")
    if not p.exists():return [np.zeros_like(row["score"])]
    with Image.open(p) as im:a=np.asarray(im.convert("RGBA")).astype(np.float32)
    r,g,b,alpha=np.moveaxis(a,2,0)
    # A normalized colour contrast controls for global illumination.
    v=(r-g if channel=="red" else b-g)/np.maximum(12,r+g+b)
    v[alpha<255]=np.nan
    sig=np.nan_to_num(sample(v,LON,LAT))*3
    return [np.clip(sig,-1,1)]
def main():
    families=[s+"_"+c for s in ("natural","phase") for c in ("red","blue")]
    jobs=[]
    for split in ("dev","selection","blind"):
        jobs.extend((p.stem,n) for p in sorted((BANK/split).glob("*.npz")) if p.stem[8:10]=="12" for n in ("natural","phase"))
    with ThreadPoolExecutor(4) as pool:status=list(pool.map(fetch,jobs))
    print(sum(status),len(jobs),flush=True)
    study.dimensions=compute
    rows=lambda s:[r for r in dataset(s,15) if r["stamp"][8:10]=="12"]
    dev=rows("dev");fit={f:fold_fit(dev,f) for f in families}
    best=max(families,key=lambda f:fit[f]["oof"])
    (HERE/"rgb-freeze.json").write_text(json.dumps(dict(best=best,fit=fit),indent=2))
    out={}
    for split in ("selection","blind"):
        sr=rows(split);out[split]={}
        for family in families if split=="selection" else [best]:
            d,_,errors=evaluate(sr,family,fit[family]["weights"])
            out[split][family]=dict(metrics=summarize(d,split),cases=len(sr),new_errors=sum(e["new"]!=e["truth"] for e in errors),
                                    fixed_errors=sum(e["new"]==e["truth"] for e in errors))
    (HERE/"rgb-results.json").write_text(json.dumps(out,indent=2))
    print(best,fit[best],out["selection"][best],out["blind"][best],flush=True)
if __name__=="__main__":main()
