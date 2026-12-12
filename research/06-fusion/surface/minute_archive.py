from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timedelta
from pathlib import Path
import json,subprocess,hashlib,gzip
from acquire import CACHE
BASE="https://ims.gov.il/en/envista_station_data_time_range/299/Rain_1_min/"
WINDOWS=[("202411100000","202501050000"),("202511240000","202601190000"),("202510270000","202511240000"),("202603150000","202604130000")]
def fetch(bounds):
    a,b=bounds;k=a.strftime("%Y%m%d%H%M")+"/"+b.strftime("%Y%m%d%H%M")
    path=CACHE/("minute-"+k.replace("/","-")+".json.gz")
    if not path.exists():
        r=subprocess.check_output(["curl","-fsSL","--compressed","--connect-timeout","4","--max-time","45","--retry","3",BASE+k+"/1/W/C/M/W"])
        rows=json.loads(r)["data"]["records"]
        if not rows:raise ValueError(k)
        if rows[0]["sid"]!="299" or rows[-1]["sid"]!="299":raise ValueError(k)
        path.write_bytes(gzip.compress(r))
    return path.name
def main():
    tasks=[]
    for l,r in WINDOWS:
        s=datetime.strptime(l,"%Y%m%d%H%M");end=datetime.strptime(r,"%Y%m%d%H%M")
        while s<end:
            t=min(end,s+timedelta(days=14))
            tasks.append((s,t));s=t
    with ThreadPoolExecutor(3) as pool:
        for f in pool.map(fetch,tasks):print(f,flush=True)
    manifest={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in CACHE.glob("minute-*.json.gz")}
    (CACHE/"minute-manifest.json").write_text(json.dumps(manifest))
if __name__=="__main__":main()
