"""Do delayed station variables improve forecasts of interval gauge rainfall?"""
from gauge import positions
from study_surface import *
from scipy.optimize import minimize
from scipy.special import expit

def dataset(split, folder=None, stamps=None):
    folder=folder if folder is not None else BANK/split; rows=[]
    if stamps is None:stamps=json.loads((folder/"index.json").read_text())
    for stamp in stamps:
        end=(as_winter(stamp)+timedelta(minutes=10)).strftime(DATE)
        weather=inputs(stamp)
        with np.load(folder/(stamp+".npz")) as z:radar=z["combined"]
        for sid,(y,x) in positions.items():
            val=obs().get(sid+"/"+end,{}).get("Rain")
            if val is None:continue
            a=np.max(radar[:2,y,x])
            nearby=np.max(radar[:2,y-1:y+2,x-1:x+2].mean(axis=(1,2)))
            logit=lambda f:np.log(np.clip(f,.01,.99)/(1-np.clip(f,.01,.99)))
            own="coast" if sid=="178" else "dagan"
            peer="dagan" if sid=="178" else "coast"
            data=[logit(a),logit(nearby),float(sid=="54"),np.log1p(weather[own+"_rain30"]),
                  np.log1p(weather[peer+"_rain30"]),(weather[own+"_rh"]-75)/15,weather["pressure_trend60"],(weather["coast_ws"]-5)/5]
            rows.append((stamp,sid,float(val)>0,np.nan_to_num(data)))
    return np.array([r[0] for r in rows]),np.array([r[1] for r in rows]),np.array([r[2] for r in rows]),np.stack([r[3] for r in rows])

def train(X,y):
    def loss(beta):
        z=beta[0]+X@beta[1:]
        return np.logaddexp(0,z).sum()-z[y].sum()+2*(beta[1:]**2).sum()
    fit=minimize(loss,np.zeros(1+X.shape[1]),method="BFGS")
    if not fit.success and np.linalg.norm(fit.jac)>1e-3:raise RuntimeError(fit.message)
    return fit.x

def measures(p,y,threshold):
    a=p>=threshold;h=int((a&y).sum());fa=int((a&~y).sum());m=int((~a&y).sum())
    return dict(cases=len(y),wet=int(y.sum()),brier=float(np.square(p-y).mean()),hits=h,false_alerts=fa,misses=m,csi=h/(h+fa+m))
def main():
    dev=dataset("dev");sel=dataset("selection")
    configs={"radar_only":[0,1,2],"radar_recent_gauge":[0,1,2,3,4],"radar_atmosphere":[0,1,2,5,6,7],"radar_all":list(range(8))}
    models={};reports={}
    for name,ix in configs.items():
        beta=train(dev[3][:,ix],dev[2])
        pd=expit(beta[0]+dev[3][:,ix]@beta[1:])
        cutoff=max(np.arange(.1,.61,.05),key=lambda c:measures(pd,dev[2],c)["csi"])
        ps=expit(beta[0]+sel[3][:,ix]@beta[1:])
        models[name]=dict(columns=ix,weights=beta.tolist(),threshold=float(cutoff))
        reports[name]=dict(dev=measures(pd,dev[2],cutoff),selection=measures(ps,sel[2],cutoff))
    winner=min(configs,key=lambda name:reports[name]["selection"]["brier"])
    dump("gauge-model-lock.json",dict(winner=winner,models=models,fit="pooled two sites, ridge 2, logistic binary next 10m rain"))
    blind=dataset("blind")
    for name in {"radar_only",winner}:
        mod=models[name];b=np.array(mod["weights"]);p=expit(b[0]+blind[3][:,mod["columns"]]@b[1:])
        reports[name]["winter"]=measures(p,blind[2],mod["threshold"])
        reports[name]["winter_by_site"]={site:measures(p[blind[1]==site],blind[2][blind[1]==site],mod["threshold"]) for site in ("178","54")}
    dump("gauge-models.json",reports)
    print(winner,reports[winner],reports["radar_only"],flush=True)
if __name__=="__main__":main()
