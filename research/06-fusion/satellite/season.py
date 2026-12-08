"""Acquire only satellite inputs for the parent's frozen additional-season evaluation."""
import csv
from datetime import datetime,timedelta
from acquire import HERE,fetch,ThreadPoolExecutor
from fields import scalar

if __name__=="__main__":
    start=datetime(2026,10,12)
    keys=[(start+timedelta(hours=3*i)).strftime("%Y%m%d%H%M") for i in range(1,42*8)]
    jobs=[(s,k) for s in keys for k in ('ir30','ir60','wv45','li30')]
    with ThreadPoolExecutor(4) as pool: results=list(pool.map(fetch,jobs))
    rows=[dict(stamp=s,split="season",**scalar(s)) for s in keys]
    with (HERE/"season.csv.part").open("w") as out:
        w=csv.DictWriter(out,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    (HERE/"season.csv.part").replace(HERE/"season.csv")
    print("downloads",sum(results),len(jobs),"rows",len(rows),"available",{k:sum(r[k] is not None for r in rows) for k in rows[0] if k not in ('split','stamp')},flush=True)
