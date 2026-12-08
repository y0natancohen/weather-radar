"""Apply previously selected ground truth methods over the independent autumn 2026 panel."""
from datetime import datetime,timedelta
from concurrent.futures import ThreadPoolExecutor
import sys,json,math
from acquire import fetch,CACHE
from minute_archive import fetch as fetch_minutes
from study_surface import inputs,obs,HERE,DATE,dump
import fresh_ground

ROOT=HERE.parent/"prospective-season"
START=datetime(2026,10,12)
def collect():
    lo=START-timedelta(days=2);end=datetime(2026,11,23)
    with ThreadPoolExecutor(2) as pool:
        fut=pool.submit(fetch,lo,end)
        cur=lo
        while cur<end:
            to=min(end,cur+timedelta(days=14));fetch_minutes((cur,to));cur=to
        rows=fut.result()
    data=json.loads((CACHE/"observations.json").read_text())
    for r in rows:
        data[r["sid"]+"/"+r["date_for_sort"]]={k:r[k] for k in ("Rain","WS","WD","RH","BP") if k in r}
    tmp=CACHE/"observations.tmp"
    tmp.write_text(json.dumps(data,separators=(",",":")))
    tmp.replace(CACHE/"observations.json")
    obs.cache_clear();inputs.cache_clear()
    out={}
    for n in range(1,42*8):
        ts=(START+timedelta(hours=3*n)).strftime(DATE)
        out[ts]={k:(None if isinstance(v,float) and not math.isfinite(v) else v) for k,v in inputs(ts).items()}
    (HERE/"season-surface-features.json").write_text(json.dumps(out,allow_nan=False,separators=(",",":")))
    print("Exported",len(out),"origins",flush=True)
def evaluate():
    import numpy as np
    from gauge15 import minute_rows
    from study_surface import as_winter
    from collections import Counter
    core=ROOT/"cache/core"
    stamps=json.loads((core/"index.json").read_text())
    result=fresh_ground.scores(stamps,core)
    # Preserve the original supplied-station 10-minute target and explicit one-minute record coverage.
    dates=[as_winter(s) for s in stamps]
    ds=minute_rows((min(dates)+timedelta(minutes=1)).strftime(DATE),(max(dates)+timedelta(minutes=10)).strftime(DATE))
    pairs=[]
    for t in dates:
        stamps10=[(t+timedelta(minutes=k)).strftime(DATE) for k in range(1,11)]
        value=obs().get("178/"+stamps10[-1],{}).get("Rain")
        if value is not None and all(k in ds for k in stamps10):
            pairs.append((sum(ds[k] for k in stamps10),float(value)))
    result["gauge_sums"]={"available":len(pairs),"match":sum(abs(a-b)<.001 for a,b in pairs),"both_explicit_zero":sum(a==0 and b==0 for a,b in pairs)}
    dump("season-gauge-results.json",result)
    print({k:(r['cases'],r['wet'],r['hits'],r['false_alerts'],r['misses'],r['brier']) for k,r in result['plus15_at_coast'].items()},flush=True)
if __name__=="__main__":(collect if sys.argv[1]=="collect" else evaluate)()
