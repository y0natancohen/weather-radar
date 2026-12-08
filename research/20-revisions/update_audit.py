"""Audit whether five-minute revisions justify changing a rain decision for the same target."""
import csv
from datetime import datetime, timedelta
import gzip
import json
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"11-gauge"))
from trial import base, issue_time, load_minutes, ZONE
MIN=timedelta(minutes=1)
PERIODS={"winter":("2025-01-05","2025-03-02"),"january":("2026-01-19","2026-02-01"),"march":("2026-03-01","2026-03-16")}


def compare(panel):
    directory=HERE.parent/("15-census" if panel=="winter" else "16-forward")
    obs=load_minutes(cache=(HERE.parent/"13-winter" if panel=="winter" else directory)/"cache/gauge")
    lo,hi=[datetime.fromisoformat(x).replace(tzinfo=ZONE) for x in PERIODS[panel]]
    with gzip.open(directory/"predictions.csv.gz","rt") as stream:
        rows={issue_time(r["scan"]):r for r in csv.DictReader(stream) if r["supported"]=="1"}
    pairs=[]
    for issue,r in rows.items():
        target=issue+10*MIN
        if not lo<=target<hi or target not in obs or issue-5*MIN not in rows:
            continue
        prev=rows[issue-5*MIN]
        if issue_time(prev["scan"])+15*MIN!=target:
            raise ValueError("Target mismatch")
        before=base([dict(horizon=15,growth=prev["growth15"])],"finalist")[0]
        after=base([dict(horizon=10,growth=r["lag15"])],"finalist")[0]
        pairs.append((target,int(obs[target]>0),before,after))
    y,before,after=np.array([r[1:] for r in pairs]).T
    diff=(before-y)**2-(after-y)**2
    thresholds={}
    for t in (.1,.3,.5):
        up=(before<t)&(after>=t)
        down=(before>=t)&(after<t)
        net=(y-(1-y)*t/(1-t))*((after>=t).astype(int)-(before>=t).astype(int))
        thresholds[str(t)]=dict(raised=int(up.sum()),raised_wet=int(y[up].sum()),lowered=int(down.sum()),
                lowered_wet=int(y[down].sum()),net_benefit_change_per_1000=float(1000*net.mean()))
    bands={}
    for label,mask in {"rise_10pp":after-before>=.1,"fall_10pp":before-after>=.1,"under_10pp":abs(after-before)<.1}.items():
        bands[label]=dict(n=int(mask.sum()),wet=int(y[mask].sum()),gain_sum=float(diff[mask].sum()))
    return dict(n=len(y),wet=int(y.sum()),thresholds=thresholds,changes=bands,brier_new=float(np.mean((after-y)**2)),
                brier_old=float(np.mean((before-y)**2)),dates=len({r[0].astimezone(ZONE).date() for r in pairs}))


if __name__=="__main__":
    out={p:compare(p) for p in PERIODS}
    (HERE/"update-audit.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    print(out)
