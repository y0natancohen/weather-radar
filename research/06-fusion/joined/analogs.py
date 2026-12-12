"""Date-balanced analog thresholds selected on weather and radar scene similarity."""
import json
import numpy as np
from bank import CACHE,HERE
from multi_model import read_tables,load,score,ARCH

SETS={
    "radar":[],
    "forecast":["nwp_rain/land","nwp_rain/contrast","nwp_atmos/sealow","nwp_atmos/landcape"],
    "observations":["gauge/coast","wind_pressure/onshore","metar/moisture","sounding/shear"],
    "cloud":["satellite/trend","satellite/offshore_contrast","satellite/texture","lightning/regional"],
}
SETS["all"]=list(dict.fromkeys(sum(SETS.values(),[])))
def scene(names):
    return np.concatenate([np.load(CACHE/(n+".npz"))["scene"] for n in names])

def vector(group,env,sc):
    radar=np.tanh(sc*np.array([6,6,12,4]))
    met=np.stack([env[k] for k in SETS[group]],axis=1) if SETS[group] else np.empty((len(sc),0))
    return np.column_stack([radar,met]) if group in ("radar","all","observations","cloud") else met

def infer(v_train,dates,table,v_eval,k):
    offsets=[]
    # Freeze training examples and evaluate a new origin using only its current covariates.
    for x in v_eval:
        ok=np.isfinite(v_train)&np.isfinite(x)
        n=ok.sum(axis=1)
        dist=np.where(n>0,np.nansum(np.where(ok,(v_train-x)**2,0),axis=1)/np.maximum(n,1) + .08*(1-n/len(x)),np.inf)
        chosen=[]; seen={}
        for j in np.argsort(dist,kind="stable"):
            d=dates[j][:8]
            if not np.isfinite(dist[j]):break
            if seen.get(d,0)>=2:continue
            chosen.append(j);seen[d]=seen.get(d,0)+1
            if len(chosen)==k:break
        if len(chosen)<4:offsets.append(0);continue
        counts=table[chosen,0,2].sum(axis=0)
        # A quiet analog set contains no local wet evidence with which to calibrate an alert.
        if counts[24,0,2]<15 or counts[24,1,2]<15:offsets.append(0);continue
        strength=max([0,-3,3,-7,7,-12,12],key=lambda v:score(counts[24+v])[0]-.0015*abs(v))
        offsets.append(strength)
    return np.array(offsets)

def stats(table,offsets):
    result=[]
    for i in range(table.shape[2]):
        delta=offsets if i in (2,3) else np.rint(.5*offsets).astype(int) if i==4 else offsets*0
        result.append(score(table[np.arange(len(table)),0,i,24+delta].sum(axis=0)))
    return np.array(result).tolist()

def main():
    tabs=read_tables(); sel,ve,_,_=load(["selection"],tabs)
    es=scene(["selection"]);rows=[]
    for extended in (False,True):
        names=["dev","replication"] if extended else ["dev"]
        t,e,dates,folds=load(names,tabs);sc=scene(names)
        for group in SETS:
            vec=vector(group,e,sc);vsel=vector(group,ve,es)
            for k in (6,16):
                offsets=np.zeros(len(t),int)
                for fold in range(4):
                    train=folds!=fold;val=~train
                    offsets[val]=infer(vec[train],dates[train],t[train],vec[val],k)
                external=infer(vec,dates,t,vsel,k)
                rows.append(dict(augmented=extended,group=group,k=k,dev_oof=stats(t,offsets),selection=stats(sel,external),
                                 dev_ref=stats(t,np.zeros(len(t),int))))
    (HERE/"analogs.json").write_text(json.dumps(rows,indent=1))
    print("top",max(rows,key=lambda r:r["selection"][2][0]))
if __name__=="__main__":main()
