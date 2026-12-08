"""Condition the minute-within-spell model on recent changes in observed and projected rain."""
import csv
import gzip
import json
import numpy as np
from scipy.special import expit
import spell

G=spell.G
HERE=spell.HERE
ARMS=("ten","twenty","joint_ten")


def design(rows,obs):
    p,live,x=spell.design(rows)
    newest=np.array([G.issue_time(r["scan"])-20*G.MINUTE for r in rows])
    gauge=np.array([[obs.get(t-i*G.MINUTE,np.nan) for i in range(40)] for t in newest])
    ok=np.isfinite(gauge).all(axis=1)
    trend=np.sign([r["growth"]-r["lag5"] for r in rows])
    options={}
    for name in ARMS:
        n=20 if name=="twenty" else 10
        recent=np.sqrt(np.mean(gauge[:,:n]>0,axis=1))
        previous=np.sqrt(np.mean(gauge[:,n:2*n]>0,axis=1))
        delta=(recent-previous)*ok
        cols=[x,ok.astype(float),recent*ok,delta,trend]
        if name=="joint_ten":
            cols+=[delta*trend]
        options[name]=np.column_stack(cols)
    return p,live,x,options,ok


def fit(rows,aux,days,obs):
    _,_,x,opts,_=design(rows,obs)
    y=np.array([r["y"] for r in rows])
    z=aux[:,1]
    scores={}
    for name,features in opts.items():
        forecasts=np.full((len(rows),2),np.nan)
        for start in range(0,56,14):
            val=(days>=start)&(days<start+14)
            use=(days<start-1)|(days>=start+15)
            occurrence=expit(x[val]@spell.logistic(x[use],z[use]))
            cond=use&z
            forecasts[val,0]=occurrence*expit(features[val]@spell.logistic(features[cond],y[cond]))
            forecasts[val,1]=expit(features[val]@spell.logistic(features[use],y[use]))
        if not np.isfinite(forecasts).all():
            raise ValueError("Incomplete winter folds")
        scores[name]=dict(zip(("spell","direct"),np.mean((forecasts-y[:,None])**2,axis=0).tolist()))
    winner=min(ARMS,key=lambda k:scores[k]["spell"])
    f=opts[winner]
    return dict(cv=scores,winner=winner,stage1=spell.logistic(x,z),stage2=spell.logistic(f[z],y[z]),
                direct=spell.logistic(f,y),n=len(rows),gauge_delay=20,window_radius=5)


def evaluate(rows,obs,lock):
    p,live,x,opts,ok=design(rows,obs)
    features=opts[lock["winner"]]
    direct=expit(features@lock["direct"])
    q=expit(x@lock["stage1"])*expit(features@lock["stage2"])
    basic=json.loads((HERE/"spell-lock.json").read_text())
    past=spell.probability(x,basic["models"]["spell5"])
    result=G.evaluate(rows,dict(growth=p,live=live,challenger=q,augmented_direct=direct,radar_spell=past),ok,obs)
    for name,reference in (("augmented_direct",direct),("radar_spell",past)):
        result["gain_vs_"+name]=G.evaluate(rows,dict(growth=reference,live=live,challenger=q),ok,obs)["gain_vs_growth"]
    return result


def main():
    obs=G.load_minutes(cache=HERE.parent/"13-winter/cache/gauge")
    lock=fit(*spell.training(obs),obs)
    dest=HERE/"depart-lock.json"
    if dest.exists() and json.loads(dest.read_text())!=lock:
        raise ValueError("Frozen model changed")
    dest.write_text(json.dumps(lock,indent=2)+"\n")
    rows=[r for r in G.load("selection") if r["horizon"]==15]
    obs=G.load_minutes(HERE.parent/"07-point/cache/gauge")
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
    (HERE/"depart-scores.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    print(lock["cv"],lock["winner"])
    for p,m in out.items():
        print(p,m["scores"]["challenger"]["brier"],m["gain_vs_growth"],m["gain_vs_augmented_direct"]["brier_skill"],m["gain_vs_radar_spell"]["brier_skill"])

if __name__=="__main__":
    main()
