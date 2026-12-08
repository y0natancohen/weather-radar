from datetime import datetime,timedelta
from pathlib import Path
import json,subprocess,sys
ROOT=Path(__file__).resolve().parent
CACHE=ROOT/"cache"
URL="https://ims.gov.il/en/envista_station_all_data_time_range/178&54/Rain&RH&WS&WD&BP/"
def fetch(start,end):
    key=start.strftime("%Y%m%d%H%M")+"/"+end.strftime("%Y%m%d%H%M")
    dst=CACHE/(key.replace("/","-")+".json")
    if not dst.exists():
        payload=subprocess.check_output(["curl","-fLsS","--connect-timeout","4","--max-time","60","--retry","3",URL+key+"/1/W/C/M/W"])
        rows=json.loads(payload)["data"]["records"]
        if not rows: raise ValueError(key)
        dst.write_bytes(payload)
    return json.loads(dst.read_text())["data"]["records"]
if __name__=="__main__":
    out={}
    for start,end in (("2024-11-09","2025-01-05"),("2025-11-23","2026-01-19"),("2025-10-26","2025-11-24"),("2026-03-15","2026-04-13"),("2026-12-06","2026-12-08")):
        d=datetime.fromisoformat(start);e=datetime.fromisoformat(end)
        while d<e:
            upto=min(d+timedelta(days=70),e)
            rows=fetch(d,upto)
            for r in rows:out[r["sid"]+"/"+r["date_for_sort"]]={k:r[k] for k in ("Rain","WS","WD","RH","BP") if k in r}
            print(d,len(rows),flush=True)
            d=upto
    (CACHE/"observations.json").write_text(json.dumps(out,separators=(",",":")))
    print(len(out),flush=True)
