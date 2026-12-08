"""Flag dates already present in archived radar training or scoring tables before choosing a new block."""
import csv
from datetime import date,timedelta
import gzip
import json
from pathlib import Path
import re

HERE=Path(__file__).resolve().parent
R=HERE.parent
SOURCES=[]
for path in sorted(R.glob("[0-2][0-9]-*/*.csv.gz")):
    if HERE in path.parents:
        continue
    with gzip.open(path,"rt") as f:
        rows=csv.DictReader(f)
        col=next((k for k in ("scan","issue_local","issue","target_utc") if k in rows.fieldnames),None)
        if col is None:continue
        days=set()
        for r in rows:
            digits=re.sub("[^0-9]","",r[col])[:8]
            if not re.fullmatch(r"20\d{6}",digits):raise ValueError((col,r[col]))
            days.add(date.fromisoformat(digits))
        SOURCES.append((str(path.relative_to(R)),days))

def audit(start):
    dates={start+timedelta(days=i) for i in range(28)}
    return {name:len(dates & used) for name,used in SOURCES if dates & used}

if __name__=="__main__":
    starts=[date.fromisoformat(d) for d in ("2026-03-16","2025-03-03","2025-01-05","2024-03-04","2023-03-06","2024-11-04")]
    out=dict(tables=[k for k,_ in SOURCES],days={d.isoformat():audit(d) for d in starts})
    (HERE/"panel-inventory.json").write_text(json.dumps(out,indent=2)+"\n")
    for k,v in out["days"].items():print(k,len(v),max(v.values(),default=0))
