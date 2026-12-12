"""Test the coastal three-day storm frequency signal directly against radar growth."""
from functools import lru_cache
import json
import numpy as np
from scipy.special import logit,expit
import coast
import radar_stations as rs

HERE,G=rs.HERE,rs.G
ARMS=("growth","frequency","quiet_radar","split_radar","amount_and_frequency")
@lru_cache(maxsize=1)
def gauge_index():
    items=sorted(coast.gauge().items());t=np.array([int(s.timestamp()//60) for s,_ in items])
    rain=np.r_[0,np.cumsum([v>0 for _,v in items])]
    return t,rain

def prepare(rows):
    p,_,x=coast.prepare(rows);t,rain=gauge_index()
    end=np.array([int(G.issue_time(r["scan"]).timestamp()//60)-95 for r in rows])
    a=np.searchsorted(t,end-3*1440,side="right");b=np.searchsorted(t,end,side="right");n=b-a
    rate=json.loads((HERE/"climate-lock.json").read_text())["rate"]
    enough=n>=.8*3*1440
    freq=np.where(enough,np.log(((rain[b]-rain[a])+1440*rate)/(n+1440)/rate),0.)
    amt=x["amount"][:,0]
    return p,enough,dict(growth=np.zeros((len(rows),1)),frequency=freq[:,None],quiet_radar=(freq*(p<.05))[:,None],
                         split_radar=np.column_stack((freq*(p<.05),freq*(p>=.05))),amount_and_frequency=np.column_stack((amt,freq)))

def run():
    a=coast.sampled("train_old");b=coast.sampled("train");pa,_,xa=prepare(a);pb,_,xb=prepare(b)
    cv={k:G.brier(b,expit(logit(pb)+xb[k]@rs.fit(a,pa,xa[k]))) for k in ARMS}
    arm=min(cv,key=cv.__getitem__);beta=rs.fit(a+b,np.r_[pa,pb],np.vstack((xa[arm],xb[arm])))
    m=dict(winner=arm,beta=beta,cv=cv);dest=HERE/"radar-climate-lock.json"
    if dest.exists() and json.loads(dest.read_text())!=m:raise ValueError("Changed radar climate fit")
    dest.write_text(json.dumps(m,indent=2)+"\n")
    out={}
    for k,rows in coast.sets():
        p,known,x=prepare(rows);q=expit(logit(p)+x[arm]@beta)
        out[k]=G.evaluate(rows,dict(growth=p,live=G.base(rows,"reference"),challenger=q),known,coast.gauge())
    (HERE/"radar-climate-scores.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
if __name__=="__main__":run()
