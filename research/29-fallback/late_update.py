"""Reissue the same gauge target after a missing radar scan actually arrives."""
from datetime import UTC,datetime,timedelta
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
R=HERE.parent
sys.path.insert(0,str(R/"28-weak"))
import offgrid_live as live

def record(early_stamp,radar_stamp):
    gauge=R/"24-stations/work/joint-live"/early_stamp/"issue.json"
    radar=R/"28-weak"/f"offgrid-live-{radar_stamp}.json"
    failed=R/"16-forward/shadow"/(early_stamp+".json")
    g,r,miss=[json.loads(path.read_bytes()) for path in (gauge,radar,failed)]
    issue=datetime.fromisoformat(g["issue"]);target=datetime.fromisoformat(g["target"])
    if miss["status"]=="recorded before issue" or datetime.fromisoformat(miss["issue"])!=issue:
        raise ValueError("Expected a missing original radar forecast")
    if r["status"]!="issued" or g["status"]!="issued" or datetime.fromisoformat(g["recorded_at"])>=issue:
        raise ValueError("Unusable original sources")
    scan=datetime.strptime(r["scan"],"%Y%m%d%H%M").replace(tzinfo=live.shadow.LOCAL)
    if scan+timedelta(minutes=25)!=target or issue+timedelta(minutes=15)!=target:
        raise ValueError("Not the central projection for this same target")
    now=datetime.now(UTC)
    if not issue<datetime.fromisoformat(r["recorded_at"])<=now<target:
        raise ValueError("Revision must use a later receipt and precede outcome")
    for key,file in r["sources"].items():
        rec=r["receipts"][key]
        if not rec["ok"] or datetime.fromisoformat(rec["receipt"])>now or sha256((R/file).read_bytes()).hexdigest()!=rec["sha256"]:
            raise ValueError("Invalid radar input")
    dest=HERE/f"update-{early_stamp}.json"
    if dest.exists():return
    result=dict(original_issue=g["issue"],target=g["target"],radar_scan=scan.isoformat(),
                original_p=g["probabilities"]["recent_climate_local"],updated_p=r["probabilities"]["nearest"],
                source_hashes={str(p.relative_to(R)):sha256(p.read_bytes()).hexdigest() for p in (gauge,radar,failed)})
    live.store_once(dest,result,target)

def verify():
    evidence=live.known_evidence(live.shadow.HERE)
    out=[]
    for f in sorted(HERE.glob("update-????????T????Z.json")):
        r=json.loads(f.read_bytes())
        t=datetime.fromisoformat(r["target"]);seen=datetime.fromisoformat(r["recorded_at"])
        if not datetime.fromisoformat(r["original_issue"])<seen<t:raise ValueError("Revision timing mismatch")
        for file,h in r["source_hashes"].items():
            if sha256((R/file).read_bytes()).hexdigest()!=h:raise ValueError("Changed receipt")
        row=dict(target=r["target"],revision_lead_minutes=(t-seen).total_seconds()/60,status="pending")
        if t in evidence:
            mm,receipt=evidence[t]
            row.update(status="verified",mm=mm,gauge_hash=receipt["sha256"],
                       brier={k:(r[k]-int(mm>0))**2 for k in ("original_p","updated_p")})
        out.append(row)
    (HERE/"updates-verified.json").write_text(json.dumps(out,indent=2)+"\n")
if __name__=="__main__":
    if sys.argv[1:]!=["--verify-only"]:record(*sys.argv[1:])
    verify()
