"""Compare first-request and retry coverage on identical pre-issue radar collection attempts."""
from datetime import datetime,timedelta
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np
from scipy.special import expit

HERE=Path(__file__).resolve().parent
FIELD=HERE.parent/"16-forward"
sys.path.insert(0,str(FIELD))
from verify_shadow import known_evidence


def main():
    observations=known_evidence(FIELD)
    mapping=json.loads((HERE.parent/"07-point/lock.json").read_bytes())["climatology"]["maps"]
    groups=[]
    for file in sorted((FIELD/"shadow").glob("*.json")):
        s=json.loads(file.read_bytes())
        if "attempts" not in s:
            continue
        frames=sorted(k for k in s["attempts"] if k!="gauge")
        if len(frames)!=4:
            raise ValueError("Unexpected frame count")
        issue=datetime.fromisoformat(s["issue"])
        first=True
        failed=set()
        for k in frames:
            events=s["attempts"][k]
            if not events or not events[0]["ok"] or datetime.fromisoformat(events[0]["receipt"])>=issue:
                first=False
                failed.add(events[0]["http"] if events else "no request")
        forecast=s["status"]=="recorded before issue"
        if forecast:
            if datetime.fromisoformat(s["recorded_at"])>=issue:
                raise ValueError("Late forecast")
            for k in frames:
                packet=s["receipts"][k]
                raw=(FIELD/"cache/shadow"/file.stem/(k+".png")).read_bytes()
                if not packet["ok"] or sha256(raw).hexdigest()!=packet["sha256"] or datetime.fromisoformat(packet["receipt"])>=issue:
                    raise ValueError("Unverified supporting radar image")
                if first and s["attempts"][k][0]["sha256"]!=packet["sha256"]:
                    raise ValueError("Different first-response radar image")
        # Both paths require the checks performed by the actual image decoder and model.
        first=first and forecast
        rows={}
        for h in (5,10,15,30,60):
            target=issue+timedelta(minutes=h)
            if target not in observations or (forecast and str(h) not in s["predictions"]):continue
            rain=int(observations[target][0]>0)
            constant=float(expit(mapping[f"10/{h}"]["beta"][0]))
            p=s["predictions"][str(h)]["growth"] if forecast else constant
            rows[h]=dict(target=target.isoformat(),y=rain,first=p if first else constant,retry=p)
        groups.append(dict(issue=issue.isoformat(),first=first,issued=forecast,first_errors=sorted(failed),labels=rows))
    t=datetime.fromisoformat("2026-12-08T03:05:00+02:00")
    trace={i:observations[t+timedelta(minutes=i)][0] for i in range(-10,11) if t+timedelta(minutes=i) in observations}
    result={}
    for h in (5,10,15,30,60):
        scored=[g["labels"][h] for g in groups if h in g["labels"]]
        if not scored:continue
        y=np.array([r["y"] for r in scored])
        d=dict(n=len(y),wet=int(y.sum()),wet_dates=len({r["target"][:10] for r in scored if r["y"]}))
        for k in ("first","retry"):
            p=np.array([r[k] for r in scored])
            d[k]=dict(brier=float(((p-y)**2).mean()),nll=float(-np.where(y,np.log(p),np.log1p(-p)).mean()),mean=float(p.mean()))
        d["changed"]=sum(r["first"]!=r["retry"] for r in scored)
        d["changed_wet"]=sum(r["first"]!=r["retry"] and r["y"]==1 for r in scored)
        result[h]=d
    out=dict(attempts=len(groups),first=sum(r["first"] for r in groups),issued=sum(r["issued"] for r in groups),scored=result,rows=groups,focus_target=t.isoformat(),focus_gauge_trace=trace)
    (HERE/"receipt-audit.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    print(out["attempts"],out["first"],out["issued"],result[15])

if __name__=="__main__":main()
