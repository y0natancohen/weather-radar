"""Count previous real issues whose verified radar quartet arrived by each off-grid issue time."""
from datetime import datetime,timedelta
from hashlib import sha256
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
FIELD=HERE.parent/"16-forward"
results=[]
for f in sorted((FIELD/"shadow").glob("*.json")):
    packet=json.loads(f.read_bytes())
    issue=datetime.fromisoformat(packet["issue"])
    scan=datetime.strptime(packet["scan"],"%Y%m%d%H%M").replace(tzinfo=issue.tzinfo)
    if issue-scan!=timedelta(minutes=10):raise ValueError("Unexpected scan age")
    ready=[]
    starts=[]
    for i in range(4):
        key=(scan-timedelta(minutes=5*i)).strftime("%Y%m%d%H%M")
        r=packet["receipts"].get(key)
        events=packet["attempts"][key] if "attempts" in packet else ([r] if r else [])
        if events:starts.append(datetime.fromisoformat(events[0]["request"]))
        if r is None or not r["ok"]:continue
        image=FIELD/"cache/shadow"/f.stem/(key+".png")
        if sha256(image.read_bytes()).hexdigest()!=r["sha256"]:raise ValueError("Radar digest mismatch")
        ready.append(datetime.fromisoformat(r["receipt"]))
    qualified=packet["status"]=="recorded before issue" and len(ready)==4
    results.append(dict(issue=issue.isoformat(),latest_receipt=max(ready).isoformat() if qualified else None,
        requests_started={str(age):len(starts)==4 and max(starts)<scan+timedelta(minutes=age) for age in (8,9,10,11,12)},
        availability={str(age):qualified and max(ready)<scan+timedelta(minutes=age) for age in (8,9,10,11,12)}))
out=dict(attempts=len(results),start_counts={age:sum(v["requests_started"][str(age)] for v in results) for age in (8,9,10,11,12)},receipt_counts={age:sum(v["availability"][str(age)] for v in results) for age in (8,9,10,11,12)},issues=results)
(HERE/"deadlines.json").write_text(json.dumps(out,indent=2)+"\n")
print(out["attempts"],out["start_counts"],out["receipt_counts"])
