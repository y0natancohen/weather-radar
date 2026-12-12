"""Test whether an older coastal gauge observation distinguishes justified upward radar revisions."""
import json
from pathlib import Path
import numpy as np
import asymmetry as a

ph=a.ph
HERE=Path(__file__).resolve().parent
WINDOWS=(0,30,60,180)


def design(rows,obs):
    p,x=a.terms(rows,"rises_only")
    deltas={}
    for window in WINDOWS:
        gate=np.ones(len(rows),bool)
        if window:
            for k,r in enumerate(rows):
                cutoff=ph.g.issue_time(r["scan"])-35*ph.g.MINUTE
                # A positive observation is sufficient. Without one, keep the incumbent.
                gate[k]=any((obs.get(cutoff-i*ph.g.MINUTE) or 0)>0 for i in range(window))
        deltas[window]=x[:,0]*gate
    return p,deltas


def weights(rows,design):
    p,x=design
    y=np.array([r["y"] for r in rows])
    w=np.asarray([r["w"] for r in rows],float)
    w/=w.sum()
    return {k:float(np.clip(np.sum(dx*w*(y-p))/(np.sum(w*dx**2)+.00003),0,1)) for k,dx in x.items()}


def main():
    ph.cv2.setNumThreads(1)
    r=HERE.parent
    files=ph.extract.index_images((*ph.extract.RADAR_FOLDERS,*ph.extract.ENRICHED,ph.POINT/"cache/radar",
            ph.POINT/"cache/replication/radar",ph.POINT/"cache/calendar",*sorted(r.glob("*/cache/radar")),
            r/"20-revisions/work/feb-cache",r/"20-revisions/work/supplement"))
    obs=ph.g.load_minutes(ph.POINT/"cache/gauge")
    old,new=[ph.panel(s,files,obs) for s in ("train_old","train")]
    da,db=design(old,obs),design(new,obs)
    co=weights(old,da)
    scores={k:ph.g.brier(new,db[0]+db[1][k]*co[k]) for k in WINDOWS}
    window=min(scores,key=scores.__getitem__)
    beta=weights(old+new,(np.r_[da[0],db[0]],{k:np.r_[da[1][k],db[1][k]] for k in WINDOWS}))[window]
    lock=dict(development=scores,window=window,coef=beta,delay=35)
    raw=json.dumps(lock,indent=2)+"\n"
    dest=HERE/"wet-rises-lock.json"
    if dest.exists() and dest.read_text()!=raw:raise ValueError("Changed model")
    dest.write_text(raw)
    result={}
    frozen=json.loads((HERE/"asymmetry-lock.json").read_text())
    def score(rows,obs):
        p,d=design(rows,obs)
        q=p+d[window]*beta
        preds=dict(growth=p,live=ph.g.base(rows,"reference"),challenger=q,rises=a.predict(rows,frozen["winner"],frozen["weights"]))
        v=ph.g.evaluate(rows,preds,np.ones(len(rows),bool),obs)
        v["changed_vs_rises"]=int((np.abs(q-preds["rises"])>1e-10).sum())
        return v
    for split in ("selection","february","november"):
        result[split]=score(ph.panel(split,files,obs),obs)
    for period in ("winter","january","february","march"):
        rows,truth,_=ph.dense(period,files)
        result["dense_"+period]=score(rows,truth)
    (HERE/"wet-rises-scores.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(lock,[(k,v["gain_vs_growth"]["brier_skill"]) for k,v in result.items()])

if __name__=="__main__":main()
