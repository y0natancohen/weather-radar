"""Check which historical gauge windows were physically available by each live issue."""
from datetime import datetime
from hashlib import sha256
import json
from gauge_backup import HERE,R,g
from observations import WINTER

FIELD=R/"16-forward"
DELAYS=(20,25,30,35,40,45,50,55,60)

def run():
    events=[];issues=[]
    for f in sorted((FIELD/"shadow").glob("*.json")):
        r=json.loads(f.read_text())
        issue=datetime.fromisoformat(r["issue"])
        issues.append((issue,f.stem,r["status"]))
        receipt=r["receipts"].get("gauge")
        if not receipt or not receipt["ok"]:continue
        received=datetime.fromisoformat(receipt["receipt"])
        data=(FIELD/"cache/shadow"/f.stem/"gauge.json").read_bytes()
        if sha256(data).hexdigest()!=receipt["sha256"]:raise ValueError("Gauge receipt mismatch")
        obs={}
        for row in json.loads(data)["data"]["records"]:
            if row["sid"]!="299":raise ValueError("Other station")
            mm=row["Rain_1_min"]
            t=datetime.fromisoformat(row["orig_winter_date"]).replace(tzinfo=WINTER)
            if mm is None:continue
            if mm<0 or t>received:raise ValueError("Invalid reading")
            obs[t]=mm
        events.append((received,obs,f.stem))
    summary=[]
    for issue,key,status in issues:
        held={};current={}
        for when,obs,stem in events:
            if when>=issue:continue
            for t,mm in obs.items():
                if t in held and held[t]!=mm:raise ValueError("Conflicting pre-issue readings")
                held[t]=mm
            if key==stem:current=obs
        def available(pool):return [delay for delay in DELAYS if all(issue-(i+delay)*g.MINUTE in pool for i in range(60))]
        summary.append(dict(issue=issue.isoformat(),status=status,one_request=available(current),all_preissue_receipts=available(held),latest_age_minutes=(issue-max(held))/g.MINUTE if held else None))
    (HERE/"gauge-receipts.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")

if __name__=="__main__":run()
