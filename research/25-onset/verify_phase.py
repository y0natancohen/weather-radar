"""Score every frozen radar timing forecast with the same exact-minute gauge receipt."""
from datetime import datetime
from hashlib import sha256
import json
from math import log
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
FIELD=HERE.parent/"16-forward"
sys.path.insert(0,str(FIELD))
from verify_shadow import known_evidence


def main():
    evidence=known_evidence(FIELD)
    rows=[]
    attempts=sorted(HERE.glob("phase-live-????????T????Z.json"))
    for f in attempts:
        r=json.loads(f.read_bytes())
        if r["status"]!="recorded before issue":
            continue
        source=FIELD/"shadow"/f.name.removeprefix("phase-live-")
        if sha256(source.read_bytes()).hexdigest()!=r["source_sha256"]:
            raise ValueError("Source issue differs from recorded hash")
        issue=datetime.fromisoformat(r["issue"])
        target=datetime.fromisoformat(r["target"])
        if datetime.fromisoformat(r["recorded_at"])>=issue or (target-issue).total_seconds()!=900:
            raise ValueError("Invalid issue or target time")
        p=r["prediction"]
        row=dict(target=r["target"],issue=r["issue"],growth=p["growth"],phase=p["corrected"],live=r["live"],
                 changed=abs(p["corrected"]-p["growth"])>1e-12)
        if target in evidence:
            mm,receipt=evidence[target]
            row.update(mm=mm,gauge_sha256=receipt["sha256"])
            y=int(mm>0)
            for m in ("growth","phase","live"):
                row[m+"_brier"]=(row[m]-y)**2
                row[m+"_nll"]=-log(row[m] if y else 1-row[m])
        rows.append(row)
    result=dict(attempts=len(attempts),issued=len(rows),verified=sum("mm" in r for r in rows),
                changed=sum(r["changed"] for r in rows),rows=rows)
    (HERE/"phase-verification.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")

if __name__=="__main__":
    main()
