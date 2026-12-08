from datetime import UTC,datetime,timedelta
from hashlib import sha256
from pathlib import Path
from zoneinfo import ZoneInfo
import gzip
import json
import subprocess
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/"07-point"))
from observations import WINTER,load_minutes

zone=ZoneInfo("Asia/Jerusalem")
start=datetime(2024,3,4,tzinfo=zone)
end=start+timedelta(weeks=4)
files={}
for i in range(4):
    lo,hi=[(start+timedelta(weeks=n)).astimezone(WINTER) for n in (i,i+1)]
    tag=f"{lo:%Y%m%d%H%M}-{hi:%Y%m%d%H%M}"
    path=HERE/f"minute-{tag}.json.gz"
    if not path.exists():
        url="https://ims.gov.il/en/envista_station_data_time_range/299/Rain_1_min/"+tag.replace("-","/")+"/1/W/C/M/W"
        raw=subprocess.check_output(["curl","-fsSL","--compressed","--connect-timeout","8","--max-time","35","--retry","1",url])
        records=json.loads(raw)["data"]["records"]
        if any(r["sid"]!="299" for r in records):raise ValueError("Station mismatch")
        tmp=path.with_suffix(".tmp");tmp.write_bytes(gzip.compress(raw,mtime=0));tmp.replace(path)
    files[path.name]=sha256(path.read_bytes()).hexdigest()
obs=load_minutes(cache=HERE)
t=start.astimezone(UTC)+timedelta(minutes=40)
stop=end.astimezone(UTC)
n=known=wet=sampled=0
dates=set()
while t<stop:
    n+=1
    if t in obs:
        known+=1
        if obs[t]>0:
            wet+=1;dates.add(t.astimezone(zone).date().isoformat())
        if obs[t]>0 or int.from_bytes(sha256(t.isoformat().encode()).digest()[:8],"big")*30<2**64:sampled+=1
    t+=timedelta(minutes=5)
out=dict(files=files,planned=n,known=known,wet=wet,wet_dates=sorted(dates),sampled=sampled)
(HERE/"availability.json").write_text(json.dumps(out,indent=2)+"\n")
print(n,known,wet,len(dates),sampled)
