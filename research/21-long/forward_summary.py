"""Score the prelocked models on supported forecasts from January 19 to March 15."""
from datetime import date
import csv
import gzip
import json
import numpy as np

import dense_transfer as dt

HERE=dt.HERE
G=dt.G
DATES={"january":("2026-01-19","2026-02-01"),"february":("2026-02-01","2026-03-01"),"march":("2026-03-01","2026-03-16")}


def run():
    nlock=json.loads((HERE/"neighborhood-lock.json").read_text())
    plock=json.loads((HERE/"path-lock.json").read_text())
    totals={}
    for h in (30,60):
        parts=[];errors=[]
        for name,bounds in DATES.items():
            lo,hi=map(date.fromisoformat,bounds)
            with gzip.open(HERE/(name+"-raw.csv.gz"),"rt") as f:
                group=[r for r in csv.DictReader(f) if int(r["horizon"])==h and r.get("supported","1")=="1" and r["y"]!=""]
            rows=[dict(scan=r["scan"],horizon=h,w=1,y=int(r["y"]),**{k:float(r[k]) for k in dt.fe.RAW+dt.fe.EXTRA}) for r in group]
            growth=G.base(rows,"finalist"); live=G.base(rows,"reference")
            base,features=dt.nb.inputs(rows); m=nlock[str(h)]
            near=dt.nb.pred(base,features[m["arm"]],m["coeff"])
            x=dt.path_model.design([dt.path_model.path_shape({l:(r["growth"+str(l)],r["live"+str(l)]) for l in dt.fe.LEADS},h) for r in rows])
            m=plock[str(h)]; peak=dt.path_model.forecast(rows,h,x[m["winner"]],m["coef"])
            dates=[(G.issue_time(r["scan"])+h*G.MINUTE).astimezone(G.ZONE).date() for r in rows]
            y=np.array([r["y"] for r in rows])
            p=np.column_stack([growth,live,near,peak])
            brier=(p-y[:,None])**2
            block=np.zeros((((hi-lo).days+1)//2,5))
            np.add.at(block,[(d-lo).days//2 for d in dates],np.column_stack([np.ones(len(y)),brier]))
            parts.append(block)
            errors.append((dates,y,p))
        y=np.concatenate([e[1] for e in errors]); prob=np.vstack([e[2] for e in errors]); dates=sum((e[0] for e in errors),[])
        totals[h]={}
        for i,arm in ((2,"neighborhood"),(3,"path")):
            gains=G.gain_intervals([block[:,[0,1,2,i+1]] for block in parts])
            metrics={}
            for k,j in (("growth",0),("live",1),("challenger",i)):
                p=prob[:,j]; loss=(p-y)**2
                metrics[k]=dict(brier=float(loss.mean()),nll=float(-np.log(np.where(y,p,1-p)).mean()),
                     mean_probability=float(p.mean()),wet_loss=float((loss*y).mean()),dry_loss=float((loss*(1-y)).mean()))
            totals[h][arm]=dict(n=len(y),wet=int(y.sum()),wet_days=len({d for d,v in zip(dates,y) if v}),
                 scores=metrics,gain_vs_growth=gains["reference"],gain_vs_live=gains["climatology"])
    (HERE/"forward.json").write_text(json.dumps(totals,indent=2,allow_nan=False)+"\n")

if __name__=="__main__":
    run()
