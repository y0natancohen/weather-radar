"""Choose a coastal gauge model across winters, then test what two reporting stations add."""
import json
import sys
import numpy as np
from scipy.special import expit,logit
from scipy.optimize import minimize
import neighbor as n
import second_site as south

HERE=n.HERE
TRAIN=("2023","2024","2025")
LOCAL=("wet","recent_rate","intensity","duration","six_hour")
REGION=("unchanged","south","southeast","both","south_pulse")
DELAY=55

def panel(year,keep_unknown=False):
    coast=n.coastal(year);site,_=south.retrieve(year);dagan,_=n.parse_station(year)
    target=np.arange(110,len(coast),10);end=target-50
    ok=np.r_[0,np.cumsum(np.isfinite(coast))];count=np.r_[0,np.cumsum(coast>0)]
    amounts=np.r_[0,np.cumsum(np.nan_to_num(coast))]
    valid=(ok[end+1]-ok[end-59]==60)
    if not keep_unknown:valid &= np.isfinite(coast[target])
    end=end[valid];target=target[valid];recent=count[end+1]-count[end-59]
    total=amounts[end+1]-amounts[end-59];early=count[end+1]-count[end-9]
    last=np.maximum.accumulate(np.where(coast>0,np.arange(len(coast)),-9999))
    gap=np.minimum(60,end-last[end]);dry=recent==0
    rr=end-59;ll=np.maximum(0,rr-360);available=ok[rr]-ok[ll]
    long=np.where(available>=342,np.log1p(100*(count[rr]-count[ll])/np.maximum(1,available)),0.)
    wet=(~dry).astype(float);rate=np.log1p(recent);pulse=np.exp(-gap/15)*wet;level=np.log1p(total)
    def cols(*x):return np.column_stack((np.ones(len(end)),*x))
    x=dict(wet=cols(wet),recent_rate=cols(wet,rate,pulse),intensity=cols(wet,level,pulse),
           duration=cols(wet,rate,level,np.log1p(early)),six_hour=cols(wet,rate,pulse,long))
    idx=(target-15-DELAY)//10
    def observed(rain):
        ids=idx[:,None]-np.arange(6)
        vals=np.where(ids>=0,rain[np.maximum(0,ids)],np.nan)
        known=np.isfinite(vals).all(axis=1)
        return np.where(known,vals.sum(axis=1),0),known
    a,sa=observed(site);b,sb=observed(dagan[:,0])
    wd=dagan[idx,1];ws=dagan[idx,2]
    br=np.arctan2((n.COAST[1]-n.BET_DAGAN[1])*np.cos(np.deg2rad(n.COAST[0])),n.COAST[0]-n.BET_DAGAN[0])
    toward=(np.cos(np.deg2rad(wd+180)-br)>.5)&(ws>=1)
    sw=dry&(a>0);se=dry&(b>0)&toward
    regional=dict(unchanged=np.zeros((len(end),1)),south=sw[:,None],southeast=se[:,None],both=np.column_stack((sw,se)),south_pulse=(dry*np.log1p(a))[:,None])
    origin=n.origin(year)
    days=[(origin+int(i)*n.MINUTE).astimezone(n.g.ZONE).date().toordinal() for i in target]
    rows=np.column_stack((days,gap,recent,np.where(np.isfinite(coast[target]),coast[target]>0,np.nan)))
    base=n.prediction(gap,recent,n.BASE);memory=expit(logit(base)+n.MEMORY["coef"]*long)
    return dict(x=x,z=regional,rows=rows,growth=base,memory=memory,dry=dry,station=sa,dagan=sb)

def fit(x,y,offset=None):
    b0=np.zeros(x.shape[1]);baseline=np.zeros(len(y)) if offset is None else logit(offset)
    penalty=np.full(len(b0),.0002)
    if offset is None:b0[0]=logit(y.mean());penalty[0]=0
    def loss(b):
        z=baseline+x@b
        return np.mean(np.logaddexp(0,z)-y*z)+penalty@(b*b),x.T@(expit(z)-y)/len(y)+2*penalty*b
    opt=minimize(loss,b0,jac=True,method="L-BFGS-B",options={"gtol":1e-9,"ftol":1e-13})
    if not opt.success:raise ValueError(opt.message)
    return opt.x.tolist()

def train(panels):
    valid={};cv={}
    def stack(parts,key,arm):return np.vstack([v[key][arm] for v in parts])
    def truth(parts):return np.concatenate([v["rows"][:,-1] for v in parts])
    for arm in LOCAL:
        valid[arm]={}
        for key,v in panels.items():
            train=[p for k,p in panels.items() if k!=key]
            coef=fit(stack(train,"x",arm),truth(train))
            valid[arm][key]=expit(v["x"][arm]@coef)
        cv[arm]=np.mean([np.mean((p-panels[k]["rows"][:,-1])**2) for k,p in valid[arm].items()])
    local=min(cv,key=cv.__getitem__);parts=list(panels.values())
    cvr={}
    for arm in REGION:
        folds=[]
        for key,v in panels.items():
            t=[p for k,p in panels.items() if k!=key]
            localcoef=fit(stack(t,"x",local),truth(t));ptrain=expit(stack(t,"x",local)@localcoef)
            b=fit(stack(t,"z",arm),truth(t),ptrain)
            q=expit(logit(valid[local][key])+v["z"][arm]@b);folds.append(np.mean((q-v["rows"][:,-1])**2))
        cvr[arm]=np.mean(folds)
    region=min(cvr,key=cvr.__getitem__)
    x=stack(parts,"x",local);y=truth(parts);b=fit(x,y)
    return dict(local=local,local_cv=cv,coef=b,region=region,region_cv=cvr,rcoef=fit(stack(parts,"z",region),y,expit(x@b)),train=list(panels),station_delay=DELAY)

def run(seasons):
    dest=HERE/"joint-lock.json"
    if dest.exists():model=json.loads(dest.read_text())
    else:
        model=train({k:panel(k) for k in TRAIN});dest.write_text(json.dumps(model,indent=2)+"\n")
    results={};combined=[]
    for year in seasons:
        v=panel(year);p=expit(v["x"][model["local"]]@model["coef"])
        q=expit(logit(p)+v["z"][model["region"]]@model["rcoef"])
        def metric(mask):
            rows=v["rows"][mask]
            out=n.compare([(rows,q[mask],p[mask],v["growth"][mask])])
            m=n.compare([(rows,p[mask],v["memory"][mask],v["growth"][mask])])
            out["local_vs_six_hour"]=m["vs_old"];out["local_vs_original"]=m["vs_constant"]
            return out
        results[year]=dict(all=metric(np.ones(len(p),bool)),dry=metric(v["dry"]),changed=int(np.sum(np.abs(q-p)>1e-8)),ashdod_available=int(sum(v["station"])))
        combined.append((v["rows"],q,p,v["growth"]))
    results["pooled"]=n.compare(combined)
    (HERE/"joint-scores.json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")

if __name__=="__main__":run(sys.argv[1:] or ("2022","2026"))
