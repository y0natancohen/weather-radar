"""Record research-only gauge probabilities using only verified receipts already on disk."""
from datetime import UTC,datetime,timedelta
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile
import sys
import numpy as np
from elapsed import prediction
from gauge_backup import HERE,R,g,LEADS
from observations import WINTER

FIELD=R/"16-forward"
DEST=HERE/"gauge-shadow"

def receipts():
    for path in sorted((FIELD/"shadow").glob("*.json")):
        rec=json.loads(path.read_text())["receipts"].get("gauge")
        if not rec or not rec["ok"]:continue
        raw=(FIELD/"cache/shadow"/path.stem/"gauge.json").read_bytes()
        digest=sha256(raw).hexdigest()
        if digest!=rec["sha256"]:raise ValueError("Gauge checksum mismatch")
        yield path.stem,datetime.fromisoformat(rec["receipt"]),digest,json.loads(raw)["data"]["records"]


def gather(deadline):
    obs={};sources={}
    for stem,when,digest,rows in receipts():
        if when>=deadline:continue
        for row in rows:
            mm=row["Rain_1_min"]
            t=datetime.fromisoformat(row["orig_winter_date"]).replace(tzinfo=WINTER)
            if row["sid"]!="299" or t>when:raise ValueError("Invalid station or future observation")
            if mm is None:continue
            if not np.isfinite(mm) or mm<0 or (t in obs and obs[t][0]!=mm):raise ValueError("Invalid rain reading")
            obs[t]=(mm,stem);sources[stem]=dict(received_at=when.isoformat(),sha256=digest)
    return obs,sources


def store_once(path,record,deadline):
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
        tmp=Path(f.name)
        try:
            now=datetime.now(UTC)
            if now>=deadline:raise ValueError("Issue time passed")
            record["recorded_at"]=now.isoformat()
            f.write((json.dumps(record,indent=2,allow_nan=False)+"\n").encode());f.flush()
            if datetime.now(UTC)>=deadline:raise ValueError("Issue time passed before recording")
            os.link(tmp,path)
        finally:
            tmp.unlink()


def record():
    now=datetime.now(UTC)
    issue=now.replace(second=0,microsecond=0)+g.MINUTE*(5-now.minute%5)
    dest=DEST/(issue.strftime("%Y%m%dT%H%MZ")+".json")
    if dest.exists():return
    obs,sources=gather(now)
    models=(HERE/"elapsed-lock.json").read_bytes();lock=json.loads(models)
    result=dict(issue=issue.astimezone(g.ZONE).isoformat(),lock_sha256=sha256(models).hexdigest(),probabilities={})
    for delay in (20,35,50):
        stamps=[issue-(delay+i)*g.MINUTE for i in range(60)]
        if not all(t in obs for t in stamps):continue
        mm=[obs[t][0] for t in stamps];used={obs[t][1] for t in stamps}
        tips=np.flatnonzero(np.array(mm)>0)
        for h in LEADS:
            p=prediction(np.array([tips[0] if len(tips) else 60]),np.array([len(tips)]),lock[str(delay+h)])[0]
            result["probabilities"][str(h)]=dict(target=(issue+h*g.MINUTE).astimezone(g.ZONE).isoformat(),p=float(p))
        result.update(delay=delay,cutoff=stamps[0].isoformat(),sources={k:sources[k] for k in sorted(used)})
        break
    result["status"]="issued" if result["probabilities"] else "no complete receipt-backed window"
    store_once(dest,result,issue)


def verification_readings(now):
    sys.path.insert(0,str(FIELD))
    from verify_shadow import known_evidence
    return {t:(mm,receipt) for t,(mm,receipt) in known_evidence(FIELD).items()
            if datetime.fromisoformat(receipt["receipt"])<=now}


def verify():
    now=datetime.now(UTC);obs=verification_readings(now);verified=[]
    for f in sorted(DEST.glob("*.json")):
        r=json.loads(f.read_text());issue=datetime.fromisoformat(r["issue"])
        if datetime.fromisoformat(r["recorded_at"])>=issue:raise ValueError("Late forecast receipt")
        for h,item in r["probabilities"].items():
            target=datetime.fromisoformat(item["target"])
            if target!=issue+int(h)*g.MINUTE:raise ValueError("Target mismatch")
            if target<=now and target in obs:
                mm,receipt=obs[target];verified.append(dict(issue=r["issue"],h=int(h),mm=mm,p=item["p"],brier=(item["p"]-int(mm>0))**2,receipt=receipt))
    (HERE/"backup-verified.json").write_text(json.dumps(verified,indent=2)+"\n")

if __name__=="__main__":
    if sys.argv[1]=="record":record()
    elif sys.argv[1]=="verify":verify()
    else:raise ValueError("Expected record or verify")
