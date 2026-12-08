"""Confirm the frozen 35-minute-delay backup on a second historical winter."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timedelta
import gzip
import subprocess
import json
import sys
import numpy as np

from winter_station import download_minute
from long_memory import vectors
from elapsed import HERE,R,g,prediction,compare
from gauge_backup import LEADS,forecast as old_forecast
from hashlib import sha256

START=datetime(2023,1,2,tzinfo=g.ZONE)
END=START+timedelta(weeks=8)

def run():
    base=HERE/"work/2023"
    folder=base/"cache/gauge";folder.mkdir(parents=True,exist_ok=True)
    download_minute.HERE=base
    periods=[(START+timedelta(weeks=j),START+timedelta(weeks=j+1)) for j in range(8)]
    def acquire(bounds):
        a,b=bounds
        dest=folder/f"minute-{a:%Y%m%d%H%M}-{b:%Y%m%d%H%M}.json.gz"
        if dest.exists():return []
        url=f"https://ims.gov.il/en/envista_station_data_time_range/299/Rain_1_min/{a:%Y%m%d%H%M}/{b:%Y%m%d%H%M}/1/W/C/M/W"
        raw=subprocess.check_output(["curl","-fsSL","--retry","2","--connect-timeout","8","--max-time","40",url])
        records=json.loads(raw)["data"]["records"]
        if any(r["sid"]!="299" for r in records):raise ValueError("Wrong gauge")
        if records:
            tmp=dest.with_suffix(".part")
            tmp.write_bytes(gzip.compress(raw,mtime=0));tmp.replace(dest)
            return []
        if b-a<=timedelta(days=1):return [a.date().isoformat()]
        missing=[]
        while a<b:
            end=min(b,a+timedelta(days=1));missing+=acquire((a,end));a=end
        return missing
    with ThreadPoolExecutor(2) as pool:missing=sum(pool.map(acquire,periods),[])
    obs=g.load_minutes(cache=folder)
    sys.path.insert(0,str(R/"08-point"))
    import new_epoch
    from datetime import timezone
    new_epoch.CACHE=base/"ten-minute";new_epoch.CACHE.mkdir(exist_ok=True)
    new_epoch.DATES={"winter_2023":(str(START.date()),str(END.date()))}
    raw_check=new_epoch.audit_gauge(obs)
    from reconcile import reconstruct
    recovered,stats=reconstruct(START,56*1440,obs,new_epoch.CACHE)
    evidence=dict(raw=raw_check,reconstruction=stats,files={f.name:sha256(f.read_bytes()).hexdigest() for f in sorted(new_epoch.CACHE.glob("*.gz"))})
    (HERE/"gauge-totals-2023.json").write_text(json.dumps(evidence,indent=2)+"\n")
    values=np.array([recovered.get(START+i*g.MINUTE,np.nan) for i in range(56*1440)])
    # A cutoff on a ten-minute boundary can be reconstructed without later rain observations.
    rows,extra=vectors(values,START.date().toordinal(),10)
    q0=prediction(rows[:,1],rows[:,2],json.loads((HERE/"elapsed-lock.json").read_text())["50"])
    memory=json.loads((HERE/"memory-lock.json").read_text())
    from scipy.special import expit,logit
    q1=expit(logit(q0)+memory["coef"]*extra[int(60*memory["hours"])])
    old=json.loads((HERE/"gauge-lock.json").read_text())["15"];rate=np.full(len(rows),old["rate"])
    prior=old_forecast(np.column_stack((rows[:,0],np.zeros(len(rows)),np.ones(len(rows)),rows[:,1:])),old)
    out=dict(start=START.isoformat(),end_exclusive=END.isoformat(),raw_known=sum(START<=t<END for t in obs),known=int(np.isfinite(values).sum()),empty_daily_queries=sorted(missing),files={f.name:sha256(f.read_bytes()).hexdigest() for f in sorted(folder.glob("*.gz"))},
             gauge=compare([(rows,q0,prior,rate)]),memory=compare([(rows,q1,q0,rate)]))
    (HERE/"winter-2023.json").write_text(json.dumps(out,indent=2)+"\n")
if __name__=="__main__":run()
