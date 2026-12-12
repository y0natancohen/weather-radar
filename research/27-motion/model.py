"""Estimate new coastal-bound echoes under alternative local displacement tracks."""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"26-survival"))
import lifetime as life

ph=life.phase
g=life.g
ARMS=("nominal","robust","separate")
OLD=json.loads((life.HERE/"lifetime-lock.json").read_bytes())["physical"]["coef"][1]

def classify(paths):
    frames=[life.extract.read(p)[0] for p in paths]
    y,x=ph.Y,ph.X
    area=np.s_[y-50:y+51,x-50:x+51]
    dx,dy=ph.velocity(frames[2][area],frames[3][area])
    if dx<=0:return (0.,0.)
    cx,cy=x-5*dx,y-5*dy
    def patch(i,u,v,radius):
        a=frames[i][v-radius:v+radius+1,u-radius:u+radius+1]
        if a.shape!=(2*radius+1,2*radius+1):raise ValueError("Clipped source patch")
        return a
    def previous(vx,vy):
        return np.logical_or.reduce([patch(i,cx-(3-i)*vx,cy-(3-i)*vy,4)>0 for i in range(3)])
    new=(patch(3,cx,cy,4)>0)&~previous(dx,dy)
    if not new.any():return (0.,0.)
    genuine=new.copy()
    for i in (1,2,3):
        u=cx-(3-i)*dx
        v=cy-(3-i)*dy
        first,last=patch(i-1,u,v,19),patch(i,u,v,19)
        if np.ptp(first[10:-10,10:-10])==0 or np.ptp(last)==0:continue
        vx,vy=ph.velocity(first,last)
        genuine &= ~previous(vx,vy)
    return (float(genuine.mean()),float((new & ~genuine).mean()))

def attach(name,rows,files):
    old=json.loads((life.HERE/f"features-{name}.json").read_bytes())
    cache=HERE/f"features-{name}.json"
    if not cache.exists():
        scans=[r["scan"] for r in rows if old[r["scan"]][1]>0]
        jobs=[[files[t] for t in life.extract.input_stamps(s)] for s in scans]
        with ThreadPoolExecutor(max_workers=4) as pool:
            values=dict(zip(scans,pool.map(classify,jobs),strict=True))
        cache.write_text(json.dumps(values)+"\n")
    values=json.loads(cache.read_bytes())
    for r in rows:
        s=r["scan"]; new=old[s][1]
        r["motion"]=values[s] if new>0 else (0.,0.)
        if not np.isclose(sum(r["motion"]),new):raise ValueError("Nominal echo classification mismatch")
    return rows

def inputs(rows,arm):
    x=np.array([r["motion"] for r in rows])
    if arm=="nominal":return x.sum(axis=1,keepdims=True)
    if arm=="robust":return x[:,:1]
    return x

def fit(rows,arm):
    x=inputs(rows,arm)
    p=logit(g.base(rows,"finalist"));y=np.array([r["y"] for r in rows])
    w=np.array([r["w"] for r in rows],float);w/=w.sum()
    def loss(b):
        q=expit(p+x@b)
        return w@(q-y)**2+.0002*(b@b),x.T@(2*w*(q-y)*q*(1-q))+.0004*b
    result=minimize(loss,np.zeros(x.shape[1]),jac=True,bounds=[(0.,3.)]*x.shape[1],method="L-BFGS-B",options=dict(gtol=1e-10,ftol=1e-15))
    if not result.success:raise ValueError(result.message)
    return result.x.tolist()

def predict(rows,arm,b):
    p=g.base(rows,"finalist");d=inputs(rows,arm)@b
    return np.where(d==0,p,expit(logit(p)+d))

def score(rows,obs,lock):
    q=predict(rows,lock["arm"],lock["coef"]);growth=g.base(rows,"finalist");live=g.base(rows,"reference")
    old=predict(rows,"nominal",[OLD]);yes=np.ones(len(rows),bool)
    result=g.evaluate(rows,dict(growth=growth,live=live,challenger=q,prior=old),yes,obs)
    result["vs_prior"]=g.evaluate(rows,dict(growth=old,live=live,challenger=q),yes,obs)["gain_vs_growth"]
    diagnostic=predict(rows,"robust",lock["robust_coef"])
    result["robust_diagnostic"]=g.evaluate(rows,dict(growth=growth,live=live,challenger=diagnostic),yes,obs)
    x=inputs(rows,"separate");y=np.array([r["y"] for r in rows])
    for label,mask in (("nominal",x.sum(axis=1)>0),("ambiguous",x[:,1]>0),("robust",x[:,0]>0),("all_ambiguous",(x[:,1]>0)&(x[:,0]==0))):
        result[label]=dict(n=int(mask.sum()),wet=int(y[mask].sum()))
    for case in result["cases"].values():
        case["robust_ambiguous_fraction"]=next(r["motion"] for r in rows if r["scan"]==case["scan"])
    return result

def main():
    ph.cv2.setNumThreads(1)
    files=life.extract.index_images((*life.extract.RADAR_FOLDERS,*life.extract.ENRICHED,ph.POINT/"cache/radar",ph.POINT/"cache/replication/radar",ph.POINT/"cache/calendar",*sorted(ph.R.glob("*/cache/radar")),ph.R/"20-revisions/work/feb-cache",ph.R/"20-revisions/work/supplement"))
    obs=g.load_minutes(ph.POINT/"cache/gauge")
    def get(name):return attach(name,ph.panel(name,files,obs),files)
    old,recent=get("train_old"),get("train")
    dev={arm:g.brier(recent,predict(recent,arm,fit(old,arm))) for arm in ARMS}
    arm=min(ARMS,key=lambda a:dev[a])
    lock=dict(arm=arm,coef=fit(old+recent,arm),robust_coef=fit(old+recent,"robust"),development=dev,baseline=g.brier(recent,g.base(recent,"finalist")))
    dest=HERE/"model-lock.json"
    raw=json.dumps(lock,indent=2)+"\n"
    if dest.exists() and dest.read_text()!=raw:raise ValueError("Frozen model changed")
    dest.write_text(raw)
    out={}
    for name in ("selection","february","november","dense_january","dense_march","dense_february","dense_winter"):
        if name.startswith("dense_"):
            rows,truth,_=ph.dense(name[6:],files);attach(name.replace("_","-"),rows,files)
        else:rows,truth=get(name),obs
        out[name]=score(rows,truth,lock)
        (HERE/"scores.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
        v=out[name]; print(name,arm,v["gain_vs_growth"]["brier_skill"],v["vs_prior"]["brier_skill"],flush=True)

if __name__=="__main__":main()
