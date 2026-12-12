import json,sys
from datetime import datetime
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"joined"))
from bank import DIRS,CENTRAL,HOME
from confirm import dayno
def pos(split,k):
    if split=="dev":return (datetime.strptime(k,"%Y%m%d%H%M")-datetime(2025,11,24)).days
    return dayno(split,k)
def calc(split,arms):
    dates=json.loads((DIRS[split]/"index.json").read_text()); n=28 if split in ("dev","selection") else 42 if split=="second_core" else 56
    totals=np.zeros((len(arms),n,3,4),int)
    for stamp in dates:
        with np.load(DIRS[split]/(stamp+".npz")) as f:
            at_risk=f["past"][-1]==0;p=f["combined"][:3];y=f["truth"][:3].any(axis=0)
            cutoff=f["cutoff"][:3]
        fields={"endpoint":p[-1],"max":p.max(axis=0),"mean":p.mean(axis=0),"union":(p>=cutoff[:,None,None]).any(axis=0),
                "compound":1-np.prod(1-p,axis=0)}
        d=pos(split,stamp)
        for i,(kind,thr) in enumerate(arms):
            pred=fields[kind]>=thr
            for z,where in enumerate((CENTRAL,~CENTRAL,HOME)):
                mask=at_risk[where];a=pred[where]&mask;b=y[where]&mask
                totals[i,d,z]+=[(a&b).sum(),(a&~b).sum(),(~a&b).sum(),mask.sum()]
    return totals

def scores(t):
    q=t.sum(axis=0)
    h,fp,fn,n=q.T
    den=h+fp+fn
    c=np.divide(h,den,out=np.full(3,np.nan),where=den>0)
    return .6*c[0]+.4*c[1]
def main():
    arms=[("endpoint",.35),("union",.5)]+[(k,c) for k in ("max","mean","compound") for c in (.20,.25,.30,.35,.40,.45,.50,.55,.60)]
    dev=calc("dev",arms)
    best=arms[max(range(len(arms)),key=lambda i:scores(dev[i]))]
    (HERE/"lock.json").write_text(json.dumps({"arm":best,"development":[[k,c,scores(a)] for (k,c),a in zip(arms,dev)]},indent=1))
    out={}
    for split in ("selection","fresh","second_core"):
        chosen=[arms[0],arms[1],best]
        arr=calc(split,chosen)
        rng=np.random.default_rng(42);days=arr.shape[1];gains=[]
        for _ in range(2000):
            start=2*rng.integers(days//2,size=days//2);ix=np.column_stack((start,start+1)).ravel()
            gains.append(scores(arr[2][ix])-scores(arr[1][ix]))
        out[split]=dict(arms=chosen,weighted=[scores(a) for a in arr],counts=arr.sum(axis=1).tolist(),interval=np.nanquantile(gains,[.025,.975]).tolist())
        print(split,out[split]["weighted"],flush=True)
    (HERE/"results.json").write_text(json.dumps(out,indent=1))
if __name__=="__main__":main()
