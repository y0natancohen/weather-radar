"""Issue a frozen exact-minute interpolation using only radar images received before issue."""
from datetime import UTC, datetime, timedelta
from hashlib import sha256
import fcntl
import json
from pathlib import Path
import sys
import numpy as np
import grid

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"25-onset"))
import phase_live as phase
from backup_shadow import store_once
from verify_shadow import known_evidence

shadow=phase.shadow
MIN=timedelta(minutes=1)
OFFSETS=(-2,-1,1,2)
LOCK=HERE.parent/"07-point/lock.json"


def plan(now):
    start=now.replace(second=0,microsecond=0)
    candidates=[]
    for i in range(1,5):
        issue=start+i*MIN
        for d in OFFSETS:
            scan=issue-(10+d)*MIN
            if scan.minute%5==0 and 75<=(issue-now).total_seconds()<=220:
                candidates.append(((issue-now).total_seconds()>180,-d,issue,scan,d))
    _,_,issue,scan,d=min(candidates)
    return issue,scan,d


def capture():
    if sha256(LOCK.read_bytes()).hexdigest()!=shadow.forecast.LOCKS[LOCK]:raise ValueError("Frozen growth lock differs")
    issue,scan,d=plan(datetime.now(UTC))
    keys=shadow.forecast.winter.input_stamps(scan.astimezone(shadow.LOCAL).strftime("%Y%m%d%H%M"))
    if len(keys)!=4:raise ValueError("Radar timestamp ambiguity")
    tag=issue.strftime("%Y%m%dT%H%MZ")
    folder=HERE/"work/offgrid"/tag
    folder.mkdir(parents=True,exist_ok=True)
    out=HERE/f"offgrid-live-{tag}.json"
    with (folder/"capture.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if out.exists():return
        files={};receipts={};jobs=[];attempts={}
        for key in keys:
            for file in sorted((shadow.HERE/"shadow").glob("*.json"),reverse=True):
                meta=json.loads(file.read_bytes())
                r=meta["receipts"].get(key)
                if not r or not r["ok"] or datetime.fromisoformat(r["receipt"])>=issue:continue
                path=shadow.HERE/"cache/shadow"/file.stem/(key+".png")
                if sha256(path.read_bytes()).hexdigest()!=r["sha256"]:raise ValueError("Cached radar digest mismatch")
                files[key]=path;receipts[key]=r;break
            if key not in files:
                files[key]=folder/(key+".png")
                jobs.append((key,f"{shadow.BASE}/sites/default/files/ims_data/map_images/IMSRadar4GIS/IMSRadar4GIS_{key}_0.png",files[key]))
        if jobs:
            attempts=shadow.collect(jobs,issue)
            receipts.update({key:events[-1] for key,events in attempts.items() if events})
        row=dict(issue=issue.astimezone(shadow.LOCAL).isoformat(),target=(issue+15*MIN).astimezone(shadow.LOCAL).isoformat(),
                 scan=keys[-1],offset=d,scan_age=10+d,attempts=attempts,receipts=receipts,
                 sources={k:str(path.relative_to(HERE.parent)) for k,path in files.items()},lock_sha256=sha256(LOCK.read_bytes()).hexdigest())
        if all(k in receipts and receipts[k]["ok"] and datetime.fromisoformat(receipts[k]["receipt"])<issue for k in keys):
            for k in keys:
                if sha256(files[k].read_bytes()).hexdigest()!=receipts[k]["sha256"]:raise ValueError("Radar receipt mismatch")
            raw=phase.projection([files[k] for k in keys])
            def probability(offset):
                n=20 if offset<0 else 35
                f=offset/(n-25)
                return float(grid.audit.g.base([dict(horizon=15,growth=(1-f)*raw[25]+f*raw[n])],"finalist")[0])
            row.update(status="issued",raw=raw,probabilities=dict(nearest=probability(0),interpolated=probability(d),
                       reversed=probability(-d),mean=float(np.mean([probability(v) for v in OFFSETS]))))
        else:
            row["status"]="missing inputs"
        store_once(out,row,issue)
        print(out.name,row["status"],row.get("probabilities"))


def verify():
    obs=known_evidence(shadow.HERE);rows=[]
    for f in sorted(HERE.glob("offgrid-live-????????T????Z.json")):
        r=json.loads(f.read_bytes());t=datetime.fromisoformat(r["target"]);issue=datetime.fromisoformat(r["issue"])
        if t-issue!=15*MIN or datetime.fromisoformat(r["recorded_at"])>=issue:raise ValueError("Invalid forecast timing")
        row=dict(issue=r["issue"],target=r["target"],status=r["status"])
        if r["lock_sha256"]!=shadow.forecast.LOCKS[LOCK]:raise ValueError("Unexpected growth lock")
        if r["status"]=="issued":
            for key,source in r["sources"].items():
                packet=r["receipts"][key]
                if not packet["ok"] or datetime.fromisoformat(packet["receipt"])>=issue or sha256((HERE.parent/source).read_bytes()).hexdigest()!=packet["sha256"]:
                    raise ValueError("Published input differs")
        if r["status"]=="issued" and t in obs:
            mm,receipt=obs[t]
            row.update(mm=mm,receipt=receipt,brier={k:(q-int(mm>0))**2 for k,q in r["probabilities"].items()})
        rows.append(row)
    (HERE/"offgrid-live-verification.json").write_text(json.dumps(rows,indent=2)+"\n")

if __name__=="__main__":
    if sys.argv[1:] not in ([],["--verify-only"]):raise ValueError("Unknown arguments")
    if not sys.argv[1:]:capture()
    verify()
