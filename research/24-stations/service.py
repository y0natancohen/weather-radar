"""Score a gauge backup only where the archived operational radar path was unavailable."""
import gzip,csv,json
import numpy as np
from scipy.special import expit
import climate as c
import joint as j
from gauge_backup import CLIMATE
from tournament import predict

def run():
    ref=j.n.g
    v=c.panel("2026");raw=j.n.coastal("2026");origin=j.n.origin("2026")
    idx=np.arange(110,len(raw),10);e=idx-50;known=np.r_[0,np.cumsum(np.isfinite(raw))]
    idx=idx[(known[e+1]-known[e-59]==60)&np.isfinite(raw[idx])]
    times=[origin+int(i)*j.n.MINUTE for i in idx]
    base=json.loads((j.HERE/"joint-lock.json").read_text());fit=json.loads((j.HERE/"climate-lock.json").read_text())
    loc=v["x"][base["local"]]@base["coef"];z=v["z"][base["region"]]@base["rcoef"]
    effect=fit["weight"]*c.cov(v,fit["rate"],fit["selected"])
    q=expit(loc+z+effect);p=expit(loc+effect)
    timeset=set(times)
    lookup={}
    with gzip.open(j.HERE.parent/"16-forward/predictions.csv.gz","rt") as f:
        for r in csv.DictReader(f):
            if r["eligible15"]!="1" or r["y15"]=="":continue
            t=ref.issue_time(r["scan"])+15*j.n.MINUTE
            if t in lookup:raise ValueError("Duplicate radar issue")
            lookup[t]=(int(r["y15"]),float(r["p_growth15"]) if r["supported"]=="1" else None)
    with gzip.open(j.HERE.parent/"21-long/february-raw.csv.gz","rt") as f:
        for r in csv.DictReader(f):
            if r['horizon']!='30':continue
            t=ref.issue_time(r['scan'])+15*j.n.MINUTE
            if t not in timeset:continue
            if t in lookup:raise ValueError("Overlapping radar panels")
            radar=ref.base([dict(horizon=15,growth=float(r["growth25"]))],"finalist")[0] if r["supported"]=="1" else None
            lookup[t]=(raw[int((t-origin)/j.n.MINUTE)]>0,radar)
    use=np.array([t in lookup for t in times]);entries=[lookup[t] for t in times if t in lookup]
    rows=v["rows"][use]
    np.testing.assert_array_equal(rows[:,-1],[r[0] for r in entries])
    available=np.array([r[1] is not None for r in entries])
    radar=np.array([r[1] if r[1] is not None else np.nan for r in entries])
    old=v["growth"][use];p=p[use];q=q[use]
    constant=float(predict([dict(age=10,horizon=15,features={})],CLIMATE)[0])
    pred={"radar_constant":np.where(available,radar,constant),"radar_old":np.where(available,radar,old),
          "radar_local":np.where(available,radar,p),"radar_new":np.where(available,radar,q),"gauge_alone":q}
    out={}
    for group,mask in (("all",np.ones(len(rows),bool)),("available",available),("missing",~available)):
        out[group]={k:j.n.compare([(rows[mask],f[mask],pred["radar_old"][mask],pred["radar_constant"][mask])]) for k,f in pred.items()}
    out["clock"]=dict(eligible_complete_gauge=len(times),matched=len(rows),available=int(available.sum()),missing=int((~available).sum()))
    (j.HERE/"service.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")

if __name__=="__main__":
    run()
