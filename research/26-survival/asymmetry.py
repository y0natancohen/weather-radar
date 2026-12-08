"""Fit separate responses to timing corrections that increase or decrease rain risk."""
import json
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"25-onset"))
import phase_error as ph

ARMS=("shared","rises_only","falls_only","separate")

def terms(rows,arm):
    p,design=ph.design(rows)
    shift=design["unit"][:,0]
    if arm=="shared":
        return p,shift[:,None]
    up=shift.clip(min=0)
    down=shift.clip(max=0)
    if arm=="separate":
        return p,np.column_stack((up,down))
    return p,(up if arm=="rises_only" else down)[:,None]


def fit(rows,arm):
    p,x=terms(rows,arm)
    y=np.array([r["y"] for r in rows])
    w=np.asarray([r["w"] for r in rows],float)
    w/=w.sum()
    return np.clip(x.T@(w*(y-p))/((x*x).T@w+.00003),0,1).tolist()


def predict(rows,arm,coef):
    p,x=terms(rows,arm)
    return p+x@coef


def main():
    ph.cv2.setNumThreads(1)
    files=ph.extract.index_images((*ph.extract.RADAR_FOLDERS,*ph.extract.ENRICHED,ph.POINT/"cache/radar"))
    obs=ph.g.load_minutes(ph.POINT/"cache/gauge")
    old,recent=[ph.panel(s,files,obs) for s in ("train_old","train")]
    dev={arm:ph.g.brier(recent,predict(recent,arm,fit(old,arm))) for arm in ARMS}
    best=min(dev,key=dev.__getitem__)
    lock=dict(winner=best,dev=dev,weights=fit(old+recent,best))
    dest=HERE/"asymmetry-lock.json"
    raw=json.dumps(lock,indent=2)+"\n"
    if dest.exists() and dest.read_text()!=raw:raise ValueError("Model changed")
    dest.write_text(raw)
    phase=json.loads((ph.HERE/"phase-lock.json").read_bytes())
    scores={}
    def score(rows,obs):
        p=predict(rows,best,lock["weights"])
        preds=dict(growth=ph.g.base(rows,"finalist"),live=ph.g.base(rows,"reference"),
                   challenger=p,phase=ph.predict(rows,phase["winner"],phase["weight"]))
        v=ph.g.evaluate(rows,preds,np.ones(len(rows),bool),obs)
        v["changes_vs_phase"]=int(np.sum(np.abs(p-preds["phase"])>1e-10))
        compared=ph.g.evaluate(rows,dict(growth=preds["phase"],live=preds["live"],challenger=p),np.ones(len(rows),bool),obs)
        v["vs_phase"]=compared["gain_vs_growth"]
        return v
    for split in ("selection","february","november"):
        scores[split]=score(ph.panel(split,files,obs),obs)
    r=HERE.parent
    allfiles=ph.extract.index_images((*ph.extract.RADAR_FOLDERS,*ph.extract.ENRICHED,ph.POINT/"cache/radar",ph.POINT/"cache/replication/radar",ph.POINT/"cache/calendar",*sorted(r.glob("*/cache/radar")),r/"20-revisions/work/feb-cache",r/"20-revisions/work/supplement"))
    for period in ("winter","january","february","march"):
        rows,truth,_=ph.dense(period,allfiles)
        scores["dense_"+period]=score(rows,truth)
    (HERE/"asymmetry-scores.json").write_text(json.dumps(scores,indent=2,allow_nan=False)+"\n")
    print(lock,[(s,v["changes_vs_phase"],v["gain_vs_growth"]["brier_skill"]) for s,v in scores.items()])

if __name__=="__main__":main()
