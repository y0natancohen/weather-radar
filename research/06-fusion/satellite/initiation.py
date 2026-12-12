"""Estimate empirical rain frequency in covert developing-cloud regimes with a radar-only control."""
import json
from datetime import datetime
import numpy as np
from study import dataset,stat,csi,STARTS
from fields import HERE,CENTRAL

LIMIT=.05
def setup(rows,mode):
    feature=[]; labels=[];weights=[]
    for row in rows:
        p,x,t=row["score"],row["upwind"],row["trend"]
        # Retain a dedicated class for missing rendered maps.
        ir=np.where(np.isfinite(x),np.digitize(x,[.32,.50,.66]),4)
        tendency=np.where(np.isfinite(t),np.digitize(t,[-.06,.06]),3)
        radar=np.digitize(p,[.001,.015,.05,.15,.25,.35,.50,.75])
        sat=ir*4+tendency
        k=radar if mode=="radar" else sat if mode=="satellite" else 20*radar+sat
        feature.append(k);labels.append(row["truth"])
    return np.stack(feature),np.stack(labels)

def fit(X,y,ix):
    w=np.broadcast_to(np.where(CENTRAL,.6/CENTRAL.sum(),.4/(~CENTRAL).sum())*CENTRAL.size,X[ix].shape)
    total=np.bincount(X[ix].ravel(),weights=w.ravel(),minlength=180)
    wet=np.bincount(X[ix].ravel(),weights=(y[ix]*w).ravel(),minlength=180)
    return (wet+1000*wet.sum()/total.sum())/(total+1000)
def score(ps,ys,baseline,t):
    out=np.zeros(4)
    for p,y,mask in zip(ps,ys,baseline):out+=stat(mask | (p>=t),y)
    return csi(out)
def run():
    dev,sel=dataset("dev",15),dataset("selection",15)
    day=np.array([(datetime.strptime(r["stamp"][:8],"%Y%m%d")-datetime(2025,11,24)).days for r in dev])
    results={}
    for mode in ("radar","satellite","both"):
        X,y=setup(dev,mode);S,sy=setup(sel,mode)
        base=[r["score"]>=r["cutoff"] for r in dev]; sb=[r["score"]>=r["cutoff"] for r in sel]
        sparse=np.stack([r["score"]<LIMIT for r in dev]); ss=np.stack([r["score"]<LIMIT for r in sel])
        oof=np.zeros_like(y,dtype=float)
        for fold in range(4):
            ix=day//7==fold
            oof[ix]=fit(X,y,~ix)[X[ix]]
        probs=fit(X,y,np.ones(len(y),bool))[S]
        oof[~sparse]=0;probs[~ss]=0
        # First option disables initiation and wins exact ties.
        tests=[(float(score(oof,y,base,t)),t) for t in (1.,.55,.45,.35,.25,.15,.10,.075,.05)]
        best=max(tests)
        new=probs>=best[1]
        hits=int((new&sy).sum());false=int((new&~sy).sum()); localhits=int((new&sy)[:,CENTRAL].sum());localfalse=int((new&~sy)[:,CENTRAL].sum())
        results[mode]=dict(base_dev=tests[0][0],oof=best[0],cut=best[1],base_sel=float(score(probs,sy,sb,1)),sel=float(score(probs,sy,sb,best[1])),
                           new_hits=hits,new_fp=false,central_hits=localhits,central_fp=localfalse,
                           eligible_wet=int((ss&sy).sum()),explored=tests)
    (HERE/"initiation-results.json").write_text(json.dumps(results,indent=2))
    print(results,flush=True)
if __name__=="__main__":run()
