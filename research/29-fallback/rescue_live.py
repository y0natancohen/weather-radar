"""Record same-target research predictions from fresh radar, the prior quartet and the local gauge."""
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC,datetime
from hashlib import sha256
import fcntl
import json
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
R=HERE.parent
sys.path[:0]=[str(R/"28-weak"),str(R/"24-stations")]
import offgrid_live as off
import joint_live as gauge

MIN=gauge.MIN

def checked(source,issue):
    receipt=source["receipt"]
    if (not receipt["ok"] or datetime.fromisoformat(receipt["receipt"])>=issue
            or sha256((R/source["file"]).read_bytes()).hexdigest()!=receipt["sha256"]):
        raise ValueError("Unverified incoming data")

def cached(keys,issue):
    files={}
    for path in sorted(off.shadow.HERE.joinpath("shadow").glob("*.json"),reverse=True):
        packet=json.loads(path.read_bytes())
        for key in keys:
            if key in files:continue
            receipt=packet["receipts"].get(key)
            if receipt and receipt["ok"] and datetime.fromisoformat(receipt["receipt"])<issue:
                src=off.shadow.HERE/"cache/shadow"/path.stem/(key+".png")
                files[key]=dict(file=str(src.relative_to(R)),receipt=receipt)
                checked(files[key],issue)
        if len(files)==len(keys):break
    return files

def capture():
    now=datetime.now(UTC)
    issue=now.replace(second=0,microsecond=0)+(5-now.minute%5)*MIN
    stamp=issue.strftime("%Y%m%dT%H%MZ"); out=HERE/f"rescue-live-{stamp}.json"
    folder=HERE/"work/rescue"/stamp;folder.mkdir(parents=True,exist_ok=True)
    with (folder/"capture.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if out.exists():return issue
        keys=[(issue-i*MIN).astimezone(gauge.ZONE).strftime("%Y%m%d%H%M") for i in (30,25,20,15,10)]
        sources=cached(keys,issue)
        jobs={key:(f"{off.shadow.BASE}/sites/default/files/ims_data/map_images/IMSRadar4GIS/IMSRadar4GIS_{key}_0.png",folder/(key+".png")) for key in keys if key not in sources}
        jobs["coast"]=(gauge.source_url(issue,"coast"),folder/"coast.json")
        def fetch(item):
            key,(url,path)=item
            margin=(issue-datetime.now(UTC)).total_seconds()-4
            if margin<1:raise ValueError("Issue deadline before retrieval")
            return key,dict(file=str(path.relative_to(R)),receipt=off.shadow.retrieve(url,path,min(18,margin)))
        with ThreadPoolExecutor(2) as pool:sources.update(dict(pool.map(fetch,jobs.items())))
        probs={};coverage={};features={}
        if sha256(off.LOCK.read_bytes()).hexdigest()!=off.shadow.forecast.LOCKS[off.LOCK]:
            raise ValueError("Calibration hash differs")
        for key,v in sources.items():
            if v["receipt"]["ok"]:checked(v,issue)
        for name,quartet in (("prior",keys[:-1]),("fresh",keys[1:])):
            if all(sources[key]["receipt"]["ok"] for key in quartet):
                projections=off.phase.projection([R/sources[key]["file"] for key in quartet])
                value=projections[25] if name=="fresh" else (projections[25]+projections[35])/2
                probs[name]=float(off.grid.audit.g.base([dict(horizon=15,growth=value)],"finalist")[0])
                features[name]=projections
        if sources["coast"]["receipt"]["ok"]:
            entry=sources["coast"];rain,_=gauge.window(issue,"coast",(R/entry["file"]).read_bytes(),datetime.fromisoformat(entry["receipt"]["receipt"]))
            empty=np.full(6,np.nan)
            coverage,_,pred=gauge.predict(rain[:60],rain[60:],empty,empty,np.nan,np.nan,gauge.frozen())
            if pred:probs["gauge"]=pred["recent_climate_local"]
        record=dict(issue=issue.astimezone(gauge.ZONE).isoformat(),target=(issue+15*MIN).astimezone(gauge.ZONE).isoformat(),sources=sources,
                    requested_frames=keys,coast_cutoff=(issue-35*MIN).isoformat(),features=features,coverage=coverage,probabilities=probs,
                    radar_lock=off.shadow.forecast.LOCKS[off.LOCK],gauge_locks={p.name:v for p,v in gauge.LOCKS.items()})
        off.store_once(out,record,issue)
        print(out,probs)
        return issue

def refresh_gauge(issue=None):
    now=datetime.now(UTC)
    if issue is None:
        issue=now.replace(second=0,microsecond=0)+(5-now.minute%5)*MIN
    if (issue-now).total_seconds()<5:return
    stamp=issue.strftime("%Y%m%dT%H%MZ")
    initial=HERE/f"rescue-live-{stamp}.json"
    r=json.loads(initial.read_bytes()); folder=HERE/"work/rescue"/stamp
    output=HERE/f"rescue-live-{stamp}-update.json"
    with (folder/"capture.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if output.exists() or "gauge" in r["probabilities"]:return
        original=r.pop("recorded_at")
        url=gauge.source_url(issue,"coast")
        attempts=[]
        for i in range(3):
            path=folder/f"coast-refresh-{i}.json"
            margin=(issue-datetime.now(UTC)).total_seconds()-4
            if margin<1:break
            receipt=off.shadow.retrieve(url,path,min(18,margin))
            entry=dict(file=str(path.relative_to(R)),receipt=receipt)
            attempts.append(entry)
            if not receipt["ok"]:continue
            checked(entry,issue)
            rain,_=gauge.window(issue,"coast",path.read_bytes(),datetime.fromisoformat(receipt["receipt"]))
            empty=np.full(6,np.nan)
            coverage,_,pred=gauge.predict(rain[:60],rain[60:],empty,empty,np.nan,np.nan,gauge.frozen())
            if pred:
                r["probabilities"]["gauge"]=pred["recent_climate_local"]
                r["coverage"]=coverage
                r["sources"]["coast"]=entry
                break
        r.update(original_recorded_at=original,original_sha256=sha256(initial.read_bytes()).hexdigest(),refresh_attempts=attempts)
        off.store_once(output,r,issue)
        print(output,r["probabilities"])

def verify():
    evidence=gauge.known_evidence(gauge.FIELD);rows=[]
    for f in sorted(HERE.glob("rescue-live-*.json")):
        r=json.loads(f.read_bytes());t=datetime.fromisoformat(r["target"]);issue=datetime.fromisoformat(r["issue"])
        if t-issue!=15*MIN or datetime.fromisoformat(r["recorded_at"])>=issue:raise ValueError("Issue deadline mismatch")
        for source in r["sources"].values():
            if source["receipt"]["ok"]:checked(source,issue)
        if "original_sha256" in r:
            original=HERE/f.name.replace("-update.json",".json")
            if sha256(original.read_bytes()).hexdigest()!=r["original_sha256"]:
                raise ValueError("Original issue hash mismatch")
        row=dict(file=f.name,issue=r["issue"],target=r["target"],probabilities=r["probabilities"])
        if t in evidence:
            mm,receipt=evidence[t];row.update(mm=mm,gauge_receipt=receipt,brier={k:(p-int(mm>0))**2 for k,p in r["probabilities"].items()})
        rows.append(row)
    (HERE/"rescue-verification.json").write_text(json.dumps(rows,indent=2)+"\n")

if __name__=="__main__":
    if sys.argv[1:] not in ([],["--verify-only"],["--refresh-gauge"]):raise ValueError("Unexpected arguments")
    if not sys.argv[1:]:
        refresh_gauge(capture())
    if sys.argv[1:]==["--refresh-gauge"]:refresh_gauge()
    verify()
