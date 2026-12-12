"""Adapt the port uplift using only earlier, already-observable coastal outcomes."""
import json
import sys
import numpy as np
from scipy.special import expit,logit
import climate as c
import joint as j

HERE=j.HERE
DEVELOPMENT=("2023","2024","2025","2022fall")
FAMILIES=("local","always","past_week","past_month","only_supported")
def risks(year,model,climate):
    v=c.panel(year);rows=v["rows"];raw=j.n.coastal(year);idx=np.arange(110,len(raw),10)
    end=idx-50;ok=np.r_[0,np.cumsum(np.isfinite(raw))]
    idx=idx[(ok[end+1]-ok[end-59]==60)&np.isfinite(raw[idx])]
    if len(idx)!=len(rows):raise ValueError("Inconsistent time grid")
    local=expit(v["x"][model["local"]]@model["coef"]+climate["weight"]*c.cov(v,climate["rate"],climate["selected"]))
    gate=v["z"]["south"][:,0].astype(bool);y=rows[:,-1]
    uplift=model["rcoef"][0]
    # At current target T, only coastal labels at or before T−50 could have been received.
    right=np.searchsorted(idx,idx-50,side="right")
    def sum_until(values):return np.r_[0,np.cumsum(np.where(gate,values,0.))]
    events=sum_until(np.ones(len(y)));wet=sum_until(y);expected=sum_until(local)
    gates={}
    for days in (7,28):
        left=np.searchsorted(idx,idx-50-days*1440,side="right")
        n=events[right]-events[left];k=wet[right]-wet[left];pred=expected[right]-expected[left]
        # One virtual wet observation at the original uplift anchors short event histories.
        alpha=np.log((k+1)/(pred+np.exp(-uplift)))
        gates[days]=(np.clip(alpha,0,2*uplift),n)
    offsets={"local":0.,"always":uplift,"past_week":gates[7][0],"past_month":gates[28][0],
             "only_supported":np.where((gates[28][1]>=6)&(gates[28][0]>.5*uplift),uplift,0.)}
    return v,local,{k:expit(logit(local)+gate*z) for k,z in offsets.items()}

def run(years):
    model=json.loads((HERE/"joint-lock.json").read_text());climate=json.loads((HERE/"climate-lock.json").read_text())
    lock=HERE/"recent-lock.json"
    if not lock.exists():
        losses={k:[] for k in FAMILIES}
        for year in DEVELOPMENT:
            v,p,probs=risks(year,model,climate);y=v["rows"][:,-1]
            for k,q in probs.items():losses[k].append(float(np.mean((q-y)**2)))
        winner=min(losses,key=lambda k:np.mean(losses[k]))
        lock.write_text(json.dumps(dict(winner=winner,development=DEVELOPMENT,losses=losses),indent=2)+"\n")
    m=json.loads(lock.read_text());results={};groups=[]
    for year in years:
        v,p,probs=risks(year,model,climate);y=v["rows"][:,-1];q=probs[m["winner"]];a=(v["rows"],q,p,v["growth"]);groups.append(a)
        results[year]=dict(selected=j.n.compare([a]),always=j.n.compare([(v["rows"],probs["always"],p,v["growth"])]),
                           local_vs_old=j.n.compare([(v["rows"],p,v["memory"],v["growth"])]),
                           changes=int((np.abs(p-q)>1e-8).sum()))
    results["pooled"]=j.n.compare(groups)
    (HERE/"recent-scores.json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")
if __name__=="__main__":run(sys.argv[1:] or ("2022","2023fall","2026"))
