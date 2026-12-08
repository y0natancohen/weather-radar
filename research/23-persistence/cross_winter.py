"""Compare two gauge winters on the same ten-minute target clock, preserving each season's blocks."""
from datetime import datetime,timedelta
import json
import numpy as np
from scipy.special import logit,expit
from elapsed import HERE,g,prediction,compare,data
from long_memory import vectors
from reconcile import reconstruct

def run():
    start=datetime(2023,1,2,tzinfo=g.ZONE);base=HERE/"work/2023"
    obs=g.load_minutes(cache=base/"cache/gauge");full,_=reconstruct(start,56*1440,obs,base/"ten-minute")
    raw=np.array([full.get(start+i*g.MINUTE,np.nan) for i in range(56*1440)])
    frozen=json.loads((HERE/"elapsed-lock.json").read_text())["50"]
    memory=json.loads((HERE/"memory-lock.json").read_text())
    rate=json.loads((HERE/"gauge-lock.json").read_text())["15"]["rate"]
    parts=[];results={}
    for origin,values in ((start,raw),(datetime(2024,1,1,tzinfo=g.ZONE),data("2024")[0])):
        rows,x=vectors(values,origin.date().toordinal(),10)
        p=prediction(rows[:,1],rows[:,2],frozen)
        q=expit(logit(p)+memory["coef"]*x[int(60*memory["hours"])])
        parts.append((rows,q,p,np.full(len(rows),rate)))
        results[str(origin.year)]=compare(parts[-1:])
    results["pooled"]=compare(parts)
    (HERE/"cross-winter.json").write_text(json.dumps(results,indent=2)+"\n")

if __name__=="__main__":run()
