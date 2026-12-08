"""Fit exact-minute probabilities directly or as P(wet spell) P(wet minute | spell)."""
from datetime import date
from hashlib import sha256
import csv
import gzip
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "18-disagreement"))
import dense

G = dense.G
ARMS = ("direct", "spell2", "spell5")
RIDGE = .0002


def design(rows):
    base, live, features = dense.inputs(rows)
    x = np.column_stack((np.ones(len(rows)), logit(base)/4, features["confidence"]))
    return base, live, x


def logistic(x, y):
    prior = np.r_[logit(np.mean(y)), np.zeros(x.shape[1]-1)]
    def objective(b):
        z = x @ b
        penalty = RIDGE * (b[1:] @ b[1:])
        gradient = x.T @ (expit(z)-y)/len(y) + 2*RIDGE*np.r_[0,b[1:]]
        return np.mean(np.logaddexp(0,z)-y*z) + penalty, gradient
    opt = minimize(objective, prior, jac=True, method="L-BFGS-B", options={"ftol":1e-14,"gtol":1e-9})
    if not opt.success:
        raise RuntimeError(opt.message)
    return opt.x.tolist()


def fit(name, x, y, aux):
    if name=="direct":
        return [logistic(x,y)]
    spell=aux[:,0 if name=="spell2" else 1]
    if np.any(y>spell):
        raise ValueError("Target event outside its containing spell")
    return [logistic(x,spell),logistic(x[spell],y[spell])]


def probability(x, model):
    return np.prod([expit(x@b) for b in model],axis=0)


def training(winter):
    rows,labels,days=[],[],[]
    for row in dense.mixture.winter_rows(15,winter):
        t=G.issue_time(row["scan"])+15*G.MINUTE
        stamps=[t+j*G.MINUTE for j in range(-5,6)]
        # Keeping all auxiliary labels on the target date keeps them inside every fold.
        if stamps[0].astimezone(G.ZONE).date()!=stamps[-1].astimezone(G.ZONE).date() or any(k not in winter for k in stamps):
            continue
        readings=[winter[k]>0 for k in stamps]
        rows.append(row)
        labels.append((any(readings[3:8]),any(readings)))
        days.append((t.astimezone(G.ZONE).date()-date(2025,1,5)).days)
    return rows,np.array(labels),np.array(days)


def freeze(rows, aux, days):
    growth,_,x=design(rows)
    y=np.array([r["y"] for r in rows])
    cvs={}
    models={}
    for name in ARMS:
        oof=np.full(len(y),np.nan)
        per_fold=[]
        for start in range(0,56,14):
            use=(days<start-1)|(days>=start+15)
            valid=(days>=start)&(days<start+14)
            model=fit(name,x[use],y[use],aux[use])
            oof[valid]=probability(x[valid],model)
            per_fold.append(float(np.mean((y[valid]-oof[valid])**2)))
        if not np.isfinite(oof).all():
            raise ValueError("Incomplete out-of-fold predictions")
        cvs[name]=dict(brier=float(np.mean((y-oof)**2)),fold_brier=per_fold,
                       nll=float(-np.mean(np.log(np.where(y,oof,1-oof)))))
        models[name]=fit(name,x,y,aux)
    return dict(winner=min(ARMS,key=lambda k:cvs[k]["brier"]),
                spell_winner=min(ARMS[1:],key=lambda k:cvs[k]["brier"]),
                models=models,cv=cvs,n=len(y),wet=int(y.sum()),spell_counts=aux.sum(axis=0).tolist(),
                ridge=RIDGE,embargo_days=1,baseline_brier=float(np.mean((y-growth)**2)),
                source_sha256=sha256((HERE.parent/"15-census/predictions.csv.gz").read_bytes()).hexdigest())


def evaluate(rows,obs,lock):
    p,live,x=design(rows)
    all_p={name:probability(x,model) for name,model in lock["models"].items()}
    q=all_p[lock["spell_winner"]]
    scores=G.evaluate(rows,{**all_p,"growth":p,"live":live,"challenger":q},np.ones(len(rows),bool),obs)
    compare=G.evaluate(rows,dict(growth=all_p["direct"],live=live,challenger=q),np.ones(len(rows),bool),obs)
    scores["gain_vs_matched_direct"]=compare["gain_vs_growth"]
    return scores


def main():
    winter=G.load_minutes(cache=HERE.parent/"13-winter/cache/gauge")
    lock=freeze(*training(winter))
    path=HERE/"spell-lock.json"
    if path.exists() and json.loads(path.read_text())!=lock:
        raise ValueError("Changed model lock")
    path.write_text(json.dumps(lock,indent=2,allow_nan=False)+"\n")
    obs=G.load_minutes(HERE.parent/"07-point/cache/gauge")
    rows=[r for r in G.load("selection") if r["horizon"]==15]
    out={"selection":evaluate(rows,obs,lock)}
    if out["selection"]["gain_vs_growth"]["brier_gain"]>0:
        folder=HERE.parent/"16-forward"
        obs=G.load_minutes(cache=folder/"cache/gauge")
        with gzip.open(folder/"predictions.csv.gz","rt") as stream:
            records=[r for r in csv.DictReader(stream) if r["supported"]=="1" and r["eligible15"]=="1" and r["y15"]!=""]
        for period in ("january","march"):
            items=[dict(scan=r["scan"],horizon=15,w=1,y=int(r["y15"]),growth=float(r["growth15"]),
                        lag5=float(r["lag15"]),live=float(r["live15"])) for r in records if r["period"]==period]
            out[period]=evaluate(items,obs,lock)
    (HERE/"spell-scores.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    print(lock["cv"],lock["n"],lock["baseline_brier"])
    for group,m in out.items():
        print(group,m["gain_vs_growth"],m["gain_vs_matched_direct"],m["scores"])

if __name__=="__main__":
    main()
