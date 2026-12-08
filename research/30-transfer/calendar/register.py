"""Choose a new spring block by date overlap and HTTP metadata only."""
from datetime import date,datetime,timedelta
from pathlib import Path
from hashlib import sha256
import csv,gzip,json,re,subprocess
from zoneinfo import ZoneInfo

HERE=Path(__file__).resolve().parent
R=HERE.parents[1]
TZ=ZoneInfo("Asia/Jerusalem")
STARTS=["2025-04-01","2026-04-13","2024-10-07","2025-05-01","2026-09-07"]
def inventory():
    seen={}
    for p in R.rglob("*.csv.gz"):
        if HERE in p.parents:continue
        with gzip.open(p,"rt") as f:
            rows=csv.DictReader(f)
            col=next((k for k in ("scan","issue_local","issue","target_utc","origin","time","target") if k in (rows.fieldnames or [])),None)
            if not col:continue
            days=set()
            for r in rows:
                value=re.sub(r"[^0-9]","",r[col])[:8]
                if re.fullmatch(r"20\d{6}",value):days.add(date.fromisoformat(value))
            if days:seen[str(p.relative_to(R))]=days
    for s in ["2021-01-04","2022-01-03","2022-11-07","2023-01-02","2023-10-02","2024-01-01","2025-01-05","2026-01-19","2026-10-12"]:
        start=date.fromisoformat(s)
        seen["eight-week gauge "+s]={start+timedelta(days=i) for i in range(56)}
    for start,n in [("2023-12-03",56),("2025-02-02",56),("2025-04-01",28),("2025-10-27",28),("2024-03-04",28),("2026-03-16",28),("2025-10-01",42),("2024-11-10",56),("2025-11-24",84),("2026-11-23",14)]:
        seen["registered "+start]={date.fromisoformat(start)+timedelta(days=i) for i in range(n)}
    return seen
def main():
    dest=HERE/"protocol.json"
    if dest.exists():return
    seen=inventory();candidate={};winner=None
    for start in STARTS:
        lo=date.fromisoformat(start);days={lo+timedelta(days=i) for i in range(28)}
        overlap={k:len(v&days) for k,v in seen.items() if v&days}
        rec=candidate[start]=dict(overlap=overlap,probes=[])
        if overlap:continue
        for i in range(4):
            key=(lo+timedelta(days=i*7)).strftime("%Y%m%d")+"1200"
            url="https://ims.gov.il/sites/default/files/ims_data/map_images/IMSRadar4GIS/IMSRadar4GIS_"+key+"_0.png"
            ans=subprocess.run(["curl","-IsL","--output","/dev/null","--write-out","%{http_code}","--connect-timeout","4","--max-time","8","--retry","1",url],capture_output=True,text=True)
            if ans.stdout in ("403","429"):raise RuntimeError("IMS access limit")
            rec["probes"].append([key,ans.stdout]);print(key,ans.stdout,flush=True)
        if sum(status=="200" for _,status in rec["probes"])>=2:
            winner=start;break
    rules=dict(times="every five minutes in UTC, all inputs and exact +15 target within the local 28-day calendar",
       selection="first non-overlap candidate with at least two of four predetermined weekly noon HTTP 200 frames",
       sample="all known wet targets; within local day dry ceil(N/30) by ascending SHA256('new-30/'+UTC issue ISO), exact inverse selection weights",
       measurements="IMS station 299 minute minute, fixed UTC+2 wall time; crosscheck 178 ten-minute amounts",
       models="frozen calibrated growth, calibrated live radar and phase-14 weather-block, no fitting",
       sources={str(p.relative_to(R)):sha256(p.read_bytes()).hexdigest() for p in [R/"07-point/lock.json",R/"14-dense/lock.json"]})
    out=dict(registered=datetime.now(TZ).isoformat(),winner=winner,rule=rules,candidates=candidate,prior_source_count=len(seen),prior_sources=sorted(seen))
    dest.write_text(json.dumps(out,indent=2)+"\n")
    print("registered",winner)
if __name__=="__main__":main()
