"""Cross-check exact-minute totals and score frozen gauge-only backups on the added dates."""
from datetime import datetime,timedelta,timezone
import gzip
import json
from pathlib import Path
import subprocess
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/"24-stations"))
import joint_live as j
from observations import load_minutes
from elapsed import compare
start=datetime(2024,3,4,tzinfo=j.ZONE).astimezone(timezone.utc)
end=datetime(2024,4,1,tzinfo=j.ZONE).astimezone(timezone.utc)
obs=load_minutes(cache=HERE)
ten=HERE/"totals.json.gz"
if not ten.exists():
    url="https://ims.gov.il/en/envista_station_all_data_time_range/178/Rain/202403040000/202404010001/1/W/C/M/W"
    body=subprocess.check_output(["curl","-fsSL","--compressed","--max-time","45","--retry","1",url])
    if not json.loads(body)["data"]["records"]:raise ValueError("Empty source")
    tmp=ten.with_suffix(".tmp");tmp.write_bytes(gzip.compress(body,mtime=0));tmp.replace(ten)
sums={};checked=missing=disagree=0
for r in json.load(gzip.open(ten,"rt"))["data"]["records"]:
    if r["sid"]!="178":raise ValueError("Unexpected station")
    t=datetime.strptime(r["date_for_sort"],"%Y%m%d%H%M").replace(tzinfo=j.STANDARD)
    value=r["Rain"]
    if value not in (None,"-"):
        if t in sums and sums[t]!=float(value):raise ValueError("Conflicting total")
        sums[t]=float(value)
bad=set();t=start+10*j.MIN
while t<=end:
    stamps=[t-i*j.MIN for i in range(10)]
    if t not in sums or not all(k in obs for k in stamps):missing+=1
    elif abs(sum(obs[k] for k in stamps)-sums[t])>1e-6:
        disagree+=1;bad.update(stamps)
    else:checked+=1
    t+=10*j.MIN
if bad:raise ValueError(f"{disagree} conflicting complete gauge intervals")
vals=np.array([obs.get(start+i*j.MIN,np.nan) for i in range(int((end-start)/j.MIN))])
models=j.frozen()
n=np.r_[0,np.cumsum(np.isfinite(vals))]
wet=np.r_[0,np.cumsum(vals>0)]
t=np.arange(110,len(vals),5);e=t-50
ok=(n[e+1]-n[e-59]==60)&np.isfinite(vals[t])
t,e=t[ok],e[ok]
counts=wet[e+1]-wet[e-59]
gap=np.minimum(60,e-np.maximum.accumulate(np.where(vals>0,np.arange(len(vals)),-9999))[e])
x=np.column_stack((np.ones(len(t)),counts>0,np.log1p(counts),np.exp(-gap/15)*(counts>0)))
right=e-59;left=np.maximum(0,right-4320);seen=n[right]-n[left]
adj=models[1]["weight"]*j.climate.cov(dict(previous=dict(three_days=(seen,wet[right]-wet[left],seen>=3456))),models[1]["rate"],"three_days")
p=j.expit(x@models[0]["coef"]+adj)
old=j.prediction(gap,counts,models[2]["50"])
days=[(start+int(i)*j.MIN).astimezone(j.ZONE).date().toordinal() for i in t]
y=vals[t]>0
rows=np.column_stack((days,y))
out=compare([(rows,p,old,np.full(len(rows),models[1]["rate"]))])
out["totals_audit"]=dict(complete_matched=checked,missing_total_or_minute=missing,conflicts=disagree)
(HERE/"backup.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
print(out["n"],out["wet"],out["vs_old"],out["totals_audit"])
