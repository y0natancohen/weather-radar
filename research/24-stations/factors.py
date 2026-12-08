"""Matched ablations and uncertainty on each held-out coastal calendar."""
import json
import numpy as np
from scipy.special import expit,logit
import climate as c
import joint as j

YEARS=("2022","2022fall","2023fall","2026","2026fall")
def run():
    m=json.loads((j.HERE/"joint-lock.json").read_text());s=json.loads((j.HERE/"climate-lock.json").read_text())
    groups={};out={}
    for year in YEARS:
        v=c.panel(year);rows=v["rows"];local_logit=v["x"][m["local"]]@m["coef"]
        delta=s["weight"]*c.cov(v,s["rate"],s["selected"]);z=v["z"][m["region"]]*np.asarray(m["rcoef"])
        probs=dict(local=expit(local_logit),local_recent=expit(local_logit+delta),joint=expit(local_logit+z.sum(axis=1)),
                   recent_south=expit(local_logit+delta+z[:,0]),recent_inland=expit(local_logit+delta+z[:,1]),
                   recent_both=expit(local_logit+delta+z.sum(axis=1)))
        out[year]={}
        for key,q in probs.items():
            item=(rows,q,probs["local_recent"],v["growth"]);groups.setdefault(key,[]).append(item)
            out[year][key]=j.n.compare([item])
    out["pooled"]={}
    for key,parts in groups.items():
        m=j.n.compare(parts);blocks=[]
        for rows,q,p,base in parts:
            y=rows[:,-1];d=rows[:,0].astype(int);idx=(d-d.min())//7
            b=np.zeros((idx.max()+1,4))
            np.add.at(b,idx,np.column_stack((np.ones(len(y)),(p-y)**2,(base-y)**2,(q-y)**2)));blocks.append(b)
        m["vs_original_7day"]=j.n.g.gain_intervals(blocks)["climatology"]
        m["vs_local_recent_7day"]=j.n.g.gain_intervals(blocks)["reference"]
        out["pooled"][key]=m
    (j.HERE/"factors.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
if __name__=="__main__":run()
