"""Cross-fit the dense radar correction before estimating its contribution to the gauge-assisted forecast."""
from datetime import date
from functools import lru_cache
import csv
import gzip
import json
import numpy as np
import dense

HERE=dense.HERE
G=dense.G
MIX=("unchanged","convex","add_residual")


def combine(name,a,weather,scalar,base):
    delta=scalar-(weather if name=="convex" else base)
    return np.clip(weather+a*delta,1e-6,1-1e-6)


def fit_blend(name,weather,scalar,base,y):
    grid=[0.] if name=="unchanged" else np.linspace(0,1,101)
    return float(min(grid,key=lambda a:np.mean((combine(name,a,weather,scalar,base)-y)**2)))


def freeze(rows,obs,weather_lock):
    y=np.array([r["y"] for r in rows])
    days=np.array([((G.issue_time(r["scan"])+15*G.MINUTE).astimezone(G.ZONE).date()-date(2025,1,5)).days for r in rows])
    base,_,features=dense.inputs(rows)
    _,_,weather,_,_=dense.mixture.prediction_inputs(rows,obs,weather_lock)
    folds=tuple(range(4))
    @lru_cache(maxsize=None)
    def allowed(test):
        use=np.ones(len(y),bool)
        for k in test:
            use &= (days<14*k-1)|(days>=14*k+15)
        return use

    @lru_cache(maxsize=None)
    def fitted(test,arm):
        use=allowed(test)
        return dense.fit(arm,features[arm][use],base[use],y[use])
    def predict(test,arm,use):
        return dense.predict(arm,features[arm][use],base[use],fitted(test,arm))
    @lru_cache(maxsize=None)
    def winner(test):
        available=allowed(test)
        loss={a:0. for a in dense.ARMS}
        for k in folds:
            if k in test:
                continue
            val=available&(days//14==k)
            exclusions=tuple(sorted((*test,k)))
            for arm in dense.ARMS:
                loss[arm]+=np.sum((predict(exclusions,arm,val)-y[val])**2)
        return min(loss,key=loss.__getitem__)
    def oof(test):
        available=allowed(test)
        q=np.full(len(y),np.nan)
        for k in folds:
            if k not in test:
                val=available&(days//14==k)
                exclusions=tuple(sorted((*test,k)))
                q[val]=predict(exclusions,winner(exclusions),val)
        if not np.isfinite(q[available]).all():
            raise ValueError("Missing training forecast")
        return q[available]

    held={arm:np.full(len(y),np.nan) for arm in MIX}
    folds_report=[]
    for k in folds:
        test=(k,)
        use=allowed(test)
        val=days//14==k
        scratch=oof(test)
        outer_arm=winner(test)
        q=predict(test,outer_arm,val)
        weights={a:fit_blend(a,weather[use],scratch,base[use],y[use]) for a in MIX}
        for a,weight in weights.items():
            held[a][val]=combine(a,weight,weather[val],q,base[val])
        folds_report.append(dict(scalar=outer_arm,blend_weights=weights,train=int(use.sum()),validation=int(val.sum())))
    losses={a:float(np.mean((p-y)**2)) for a,p in held.items()}
    mode=min(losses,key=losses.__getitem__)
    scalar=winner(())
    weight=fit_blend(mode,weather,oof(()),base,y)
    return dict(blend=mode,weight=weight,scalar=scalar,coefficients=fitted((),scalar),winter_cv=losses,
                folds=folds_report,embargo_days=1,n=len(rows),wet=int(y.sum()))


def evaluate(rows,obs,weather_lock,lock):
    p,live,feat=dense.inputs(rows)
    q=dense.predict(lock["scalar"],feat[lock["scalar"]],p,lock["coefficients"])
    _,_,weather,state,_=dense.mixture.prediction_inputs(rows,obs,weather_lock)
    pred=combine(lock["blend"],lock["weight"],weather,q,p)
    return G.evaluate(rows,dict(growth=p,live=live,challenger=pred,weather=weather,scalar=q),state!="missing",obs)


def run():
    weather=json.loads((HERE.parent/"14-dense/lock.json").read_text())
    obs=G.load_minutes(cache=HERE.parent/"13-winter/cache/gauge")
    lock=freeze(dense.mixture.winter_rows(15,obs),obs,weather)
    path=HERE/"blend-lock.json"
    if path.exists() and json.loads(path.read_text())!=lock:
        raise ValueError("Changed frozen blend")
    path.write_text(json.dumps(lock,indent=2)+"\n")
    obs=G.load_minutes(HERE.parent/"07-point/cache/gauge")
    rows=[r for r in G.load("selection") if r["horizon"]==15]
    selection=evaluate(rows,obs,weather,lock)
    out=dict(selection=selection)
    if selection["gain_vs_growth"]["brier_gain"]>0:
        directory=HERE.parent/"16-forward"
        obs=G.load_minutes(cache=directory/"cache/gauge")
        with gzip.open(directory/"predictions.csv.gz","rt") as stream:
            items=[r for r in csv.DictReader(stream) if r["supported"]=="1" and r["eligible15"]=="1" and r["y15"]!=""]
        for period in ("january","march"):
            rows=[dict(scan=r["scan"],horizon=15,w=1,y=int(r["y15"]),growth=float(r["growth15"]),
                       live=float(r["live15"]),lag5=float(r["lag15"])) for r in items if r["period"]==period]
            out[period]=evaluate(rows,obs,weather,lock)
    (HERE/"blend-scores.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    print(lock)
    for key,m in out.items():
        print(key,m["gain_vs_growth"],m["scores"]["challenger"])

if __name__=="__main__":
    run()
