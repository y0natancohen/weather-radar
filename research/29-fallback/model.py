"""Learn a radar–gauge fallback on simulated winter delays and score later weather and archive gaps."""
from datetime import date,datetime
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit

HERE=Path(__file__).resolve().parent
R=HERE.parent
sys.path[:0]=[str(R/"28-weak"),str(R/"24-stations")]
import stale_radar as stale
import climate as climate

G=stale.g
AGES=(15,20,25,30,35)
ARMS=("radar","blend","by_age","by_risk","choose_source")
GAUGE_LOCK=json.loads((R/"25-onset/outage-lock.json").read_bytes())


def gauge(year,current=False):
    c=climate
    v=c.panel(year);x=c.j.n.coastal(year)
    ids=np.arange(110,len(x),10)
    known=np.r_[0,np.cumsum(np.isfinite(x))]
    ids=ids[(known[ids-49]-known[ids-109]==60)&np.isfinite(x[ids])]
    np.testing.assert_array_equal(x[ids]>0,v["rows"][:,-1])
    m=GAUGE_LOCK["joint"];s=GAUGE_LOCK["climate"]
    if current:
        m=json.loads((R/"24-stations/joint-lock.json").read_bytes());s=json.loads((R/"24-stations/climate-lock.json").read_bytes())
    q=expit(v["x"][m["local"]]@m["coef"]+s["weight"]*c.cov(v,s["rate"],s["selected"]))
    t=c.j.n.origin(year)
    return {t+int(i)*G.MINUTE:(float(p),int(x[i]>0)) for i,p in zip(ids,q,strict=True)}


def dataset(period,forecasts):
    lo,hi,_,folder=stale.PERIODS[period]
    raw=[r for r in stale.read(R/"21-long"/f"{period}-raw.csv.gz") if r["horizon"]=="30"]
    clock=raw if period=="february" else stale.read(R/folder/"predictions.csv.gz")
    states={G.issue_time(r["scan"]):r["supported"]=="1" for r in clock}
    fields={G.issue_time(r["scan"]):r for r in raw if r.get("supported","1")=="1"}
    simulated={age:[] for age in AGES}
    outages=[];coverage={"planned":0,"missing_fresh":0,"all_missing_wet":0}
    for issue,supported in states.items():
        t=issue+15*G.MINUTE
        if not lo<=t.astimezone(G.ZONE).date().isoformat()<hi or t not in forecasts:continue
        gauge_p,y=forecasts[t]
        day=t.astimezone(G.ZONE).date().toordinal()
        coverage["planned"]+=1
        if not supported:
            coverage["missing_fresh"]+=1
            coverage["all_missing_wet"]+=y
        if supported and issue not in fields:continue
        fresh=G.base([dict(horizon=15,growth=fields[issue]["growth25"])],"finalist")[0] if supported else np.nan
        live=G.base([dict(horizon=15,live=fields[issue]["live25"])],"reference")[0] if supported else np.nan
        for age in AGES:
            earlier=issue-(age-10)*G.MINUTE
            if earlier not in fields:continue
            v=fields[earlier]
            leads=(25,35,40,65)
            proxy=float(np.interp(age+15,leads,[float(v[f"growth{j}"]) for j in leads]))
            radar=G.base([dict(horizon=15,growth=proxy)],"finalist")[0]
            sample=[day,age,y,radar,gauge_p,fresh,live,int(t.timestamp())]
            if not supported:
                outages.append(sample)
                break
            simulated[age].append(sample)
    return {age:np.asarray(v) for age,v in simulated.items()},np.asarray(outages),coverage


def labels(rows,arm):
    if arm=="by_age":return (rows[:,1]>=25).astype(int)
    if arm=="by_risk":return (rows[:,3]>=.1).astype(int)
    return np.zeros(len(rows),int)


def fit(rows,arm):
    groups=labels(rows,arm);res=[]
    for k in range(2 if arm in ("by_age","by_risk") else 1):
        a=rows[groups==k]
        if len(a)==0:raise ValueError("Empty development stratum")
        delta=a[:,4]-a[:,3]
        w=np.clip(np.sum(delta*(a[:,2]-a[:,3]))/(np.sum(delta**2)+.01),0,1)
        if arm=="choose_source":w=float(w>.5)
        res.append(0. if arm=="radar" else float(w))
    return res


def predict(rows,arm,weights):
    w=np.asarray(weights)[labels(rows,arm)]
    return rows[:,3]+w*(rows[:,4]-rows[:,3])


def score(rows,arm,w):
    if not len(rows):return dict(n=0)
    day,age,y,radar,gauge_p,fresh,live,_=rows.T
    q=predict(rows,arm,w)
    loss=(q-y)**2
    out=dict(n=len(y),wet=int(y.sum()),wet_dates=len(set(day[y==1])),ages={str(a):int(sum(age==a)) for a in AGES},metrics={})
    probs=dict(challenger=q,radar=radar,gauge=gauge_p)
    if np.isfinite(fresh).all():probs.update(fresh_growth=fresh,fresh_live=live)
    rng=np.random.default_rng(290)
    block=((day-day.min())//2).astype(int)
    picks=rng.integers(block.max()+1,size=(5000,block.max()+1))
    for k,p in probs.items():
        l=(p-y)**2
        sums=np.column_stack([np.bincount(block,weights=x) for x in (l,loss,np.ones(len(y)))])
        b=sums[picks].sum(axis=1);b=b[b[:,2]>0]
        out["metrics"][k]=dict(brier=float(l.mean()),mean_probability=float(p.mean()),nll=float(-np.log(np.where(y,p,1-p)).mean()),
                               wet_contribution=float((y*l).mean()),dry_contribution=float(((1-y)*l).mean()),
                               relative_gain=float(1-loss.mean()/l.mean()),gain_ci=np.quantile((b[:,0]-b[:,1])/b[:,2],[.025,.975]).tolist(),
                               skill_ci=np.quantile(1-b[:,1]/b[:,0],[.025,.975]).tolist())
    out["worst_vs_radar"]=dict(timestamp=datetime.fromtimestamp(rows[np.argmax(loss-(radar-y)**2),7],G.ZONE).isoformat(),
                              gain=float(np.min((radar-y)**2-loss)))
    return out


def examples(rows):
    delta=(rows[:,4]-rows[:,2])**2-(rows[:,3]-rows[:,2])**2
    cases={}
    for name,i in (("radar_better",np.argmax(delta)),("gauge_better",np.argmin(delta))):
        d,age,y,p,q,_,_,stamp=rows[i]
        cases[name]=dict(target=datetime.fromtimestamp(stamp,G.ZONE).isoformat(),wet=int(y),age=int(age),radar=p,gauge=q)
    return cases


def main():
    dev,gaps,coverage=dataset("winter",gauge("2025"))
    rows=np.vstack(list(dev.values()))
    folds=((rows[:,0]-date(2025,1,5).toordinal())//14).astype(int)
    dev_scores={}
    for arm in ARMS:
        pred=np.empty(len(rows))
        for fold in np.unique(folds):
            mask=folds==fold;lo,hi=rows[mask,0].min(),rows[mask,0].max()
            train=rows[(rows[:,0]<lo-1)|(rows[:,0]>hi+1)]
            pred[mask]=predict(rows[mask],arm,fit(train,arm))
        dev_scores[arm]=float(np.mean((pred-rows[:,2])**2))
    arm=min(dev_scores,key=dev_scores.__getitem__);w=fit(rows,arm)
    lock=dict(training="winter 2025",cross_validation=dev_scores,arm=arm,weights=w,gauge_training=GAUGE_LOCK["training"])
    path=HERE/"lock.json";raw=json.dumps(lock,indent=2)+"\n"
    if path.exists() and path.read_text()!=raw:raise ValueError("Lock changed")
    path.write_text(raw)
    out={"development_gaps":dict(clock=coverage,score=score(gaps,arm,w))}
    groups=[];ages={a:[] for a in AGES}
    forecasts=gauge("2026")
    for period in ("january","february","march"):
        sim,actual,clock=dataset(period,forecasts)
        groups.append(actual)
        out[period]=dict(clock=clock,gaps=score(actual,arm,w),simulated={a:score(vals,arm,w) for a,vals in sim.items()})
        for a in AGES:ages[a].append(sim[a])
    out["confirmation_gaps"]=score(np.vstack(groups),arm,w)
    out["confirmation_simulated"]={a:score(np.vstack(vals),arm,w) for a,vals in ages.items()}
    common=set.intersection(*(set(np.vstack(ages[a])[:,7]) for a in AGES))
    operational=gauge("2026",current=True)
    out["common_and_operational_gauge"]={}
    for age in AGES:
        a=np.vstack(ages[age])
        a=a[np.isin(a[:,7],list(common))].copy()
        for i,t in enumerate(a[:,7]):
            value,y=operational[datetime.fromtimestamp(t,G.ZONE)]
            if y!=a[i,2]:raise ValueError("Gauge target mismatch")
            a[i,4]=value
        out["common_and_operational_gauge"][age]=dict(score=score(a,arm,w),examples=examples(a))
    (HERE/"scores.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    print(lock)
    for a,v in out["confirmation_simulated"].items():print(a,v["n"],v["wet"],v["metrics"]["radar"]["relative_gain"],v["metrics"]["gauge"]["relative_gain"],v["metrics"]["radar"]["skill_ci"])
    print("gaps",out["confirmation_gaps"])
if __name__=="__main__":main()
