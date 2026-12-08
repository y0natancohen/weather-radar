"""Shadow an age-matched forecast using the immutable research station snapshot."""
from datetime import UTC,datetime
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np
from scipy.special import expit
from stale_coast import DELAYS,HERE
import joint_live as live


def capture(folder):
    issued=json.loads((folder/"issue.json").read_bytes())
    issue=datetime.fromisoformat(issued["issue"])
    if datetime.now(UTC)>=issue:
        raise ValueError("Issue deadline has passed")
    source=issued["used"]["coast"]
    receipt=next(r for r in issued["attempts"]["coast"] if r["file"]==source)
    raw=(folder/source).read_bytes()
    received=datetime.fromisoformat(receipt["receipt"])
    if not receipt["ok"] or received>=issue or sha256(raw).hexdigest()!=receipt["sha256"]:
        raise ValueError("Invalid coastal receipt")
    values,_=live.window(issue,"coast",raw,received)
    frozen=(HERE/"stale-lock.json").read_bytes()
    model=json.loads(frozen)
    for age in DELAYS:
        history=values[age-35:age-35+60]
        if np.isfinite(history).all():
            tips=np.flatnonzero(history>0)
            features=[1,int(len(tips)>0),np.log1p(len(tips)),np.exp(-tips[0]/15) if len(tips) else 0]
            result=dict(issue=issued["issue"],target=issued["target"],cutoff=(issue-age*live.MIN).isoformat(),
                        coast_age_minutes=age,wet_minutes=len(tips),coast_receipt=receipt,lock_sha256=sha256(frozen).hexdigest(),
                        probability=float(expit(np.dot(features,model[str(age)]["b"]))),
                        climatology=model["35"]["rate"],research_only=True)
            live.store_once(HERE/("stale-"+folder.name+".json"),result,issue)
            return
    raise ValueError("No supported coastal hour")

if __name__=="__main__":
    if sys.argv[1:] == ["--verify-only"]:
        evidence=live.known_evidence(live.FIELD)
        out=[]
        for f in sorted(HERE.glob("stale-????????T????Z.json")):
            r=json.loads(f.read_text())
            target=datetime.fromisoformat(r["target"])
            if datetime.fromisoformat(r["recorded_at"])>=datetime.fromisoformat(r["issue"]):
                raise ValueError("Late recording")
            if target not in evidence:
                out.append(dict(target=r["target"],status="pending"))
                continue
            mm,receipt=evidence[target]
            out.append(dict(target=r["target"],status="verified",mm=mm,receipt=receipt,
                            brier=(r["probability"]-int(mm>0))**2,constant_brier=(r["climatology"]-int(mm>0))**2))
        (HERE/"stale-verification.json").write_text(json.dumps(out,indent=2)+"\n")
    else:
        capture(Path(sys.argv[1]))
