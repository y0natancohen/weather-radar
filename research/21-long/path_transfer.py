"""Check a frozen trajectory correction across the same verification times at two stations."""
from datetime import datetime
import json
import sys
import numpy as np
import path

G=path.g
sys.modules.pop("judge",None)
sys.path.insert(0,str(path.POINT.parent))
sys.path.insert(0,str(path.POINT))
import second_station as inland


def verify(panels,obs,h,model):
    blocks=[]; pooled=[]; xx=[]
    result={}
    def scores(rows, vectors):
        x=path.design(vectors)[model["winner"]]
        p=path.forecast(rows,h,x,model["coef"])
        growth=G.base(rows,"finalist"); live=G.base(rows,"reference")
        m=G.evaluate(rows,dict(growth=growth,live=live,challenger=p),np.ones(len(p),bool),obs)
        w=np.array([r["w"] for r in rows]); y=np.array([r["y"] for r in rows])
        return m,np.column_stack([w,w*(growth-y)**2,w*(live-y)**2,w*(p-y)**2])
    for split,(rows,vectors) in panels.items():
        m,sums=scores(rows,vectors)
        lo,hi=map(datetime.fromisoformat,inland.PERIODS[split])
        block=np.zeros((((hi-lo).days+1)//2,4))
        idx=[((G.issue_time(r["scan"])+h*G.MINUTE).astimezone(G.ZONE).date()-lo.date()).days//2 for r in rows]
        np.add.at(block,idx,sums)
        blocks.append(block); pooled+=rows; xx+=vectors
        result[split]=m
    m,_=scores(pooled,xx)
    ci=G.gain_intervals(blocks); m.update(gain_vs_growth=ci["reference"],gain_vs_live=ci["climatology"])
    result["pooled"]=m
    return result


def main():
    lock=json.loads((path.HERE/"path-lock.json").read_text())
    obs=inland.inland_observations(inland.SPLITS); coastal=G.load_minutes(path.POINT/"cache/gauge")
    out={}
    for h in path.LEADS:
        panels={}; coast={}
        for split in inland.SPLITS:
            weights=json.loads((path.POINT/(split+"-design.json")).read_text())["weights"]
            fields=json.loads((inland.CACHE/(split+"-radar.json")).read_text())
            rows=[]; vectors=[]
            for s,arr in sorted(fields.items()):
                t=G.issue_time(s)+h*G.MINUTE
                if t not in obs or t not in coastal: continue
                projections={lead:(growth,live) for lead,(live,growth) in zip(inland.LEADS,arr,strict=True)}
                growth,live=projections[h+10]
                rows.append(dict(scan=s,horizon=h,w=weights[s],y=int(obs[t]>0),growth=growth,live=live))
                vectors.append(path.path_shape(projections,h))
            panels[split]=rows,vectors
            matched={r["scan"] for r in rows}
            rc,xc=path.load(split,h,coastal); vec=xc["shape"]
            coast[split]=([r for r in rc if r["scan"] in matched],[v for r,v in zip(rc,vec,strict=True) if r["scan"] in matched])
        out[h]=dict(inland=verify(panels,obs,h,lock[str(h)]),coast=verify(coast,coastal,h,lock[str(h)]))
    (path.HERE/"path-transfer.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
