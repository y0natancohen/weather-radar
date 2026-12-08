"""Issue the frozen station-history comparison using a timestamped gauge response."""
from datetime import UTC,datetime,timedelta,timezone
from hashlib import sha256
import json,math
from pathlib import Path
import sys
import numpy as np
from scipy.special import expit,logit

HERE=Path(__file__).resolve().parent
R=HERE.parent
sys.path.insert(0,str(R/"23-persistence"))
from elapsed import prediction
from gauge_backup import g
from backup_shadow import store_once,verification_readings
sys.path.insert(0,str(R/"16-forward"))
from shadow import retrieve,STANDARD,BASE

def capture():
    now=datetime.now(UTC)
    issue=now.replace(second=0,microsecond=0)+(5-now.minute%5)*g.MINUTE
    tag=issue.strftime("%Y%m%dT%H%MZ")
    folder=HERE/"work/field"/(tag+"-inclusive")
    folder.mkdir(parents=True,exist_ok=True)
    dest=folder/"issue.json"
    if dest.exists():return
    cutoff=issue-35*g.MINUTE
    start=cutoff-419*g.MINUTE
    stop=cutoff+g.MINUTE
    url=(f"{BASE}/en/envista_station_data_time_range/299/Rain_1_min/"
         f"{start.astimezone(STANDARD):%Y%m%d%H%M}/{stop.astimezone(STANDARD):%Y%m%d%H%M}/1/W/C/M/W")
    raw=folder/"raw.json"
    budget=(issue-datetime.now(UTC)).total_seconds()-2
    if budget<1:raise ValueError("Issue deadline too close")
    receipt=retrieve(url,raw,min(20,budget))
    result=dict(issue=issue.astimezone(g.ZONE).isoformat(),target=(issue+15*g.MINUTE).astimezone(g.ZONE).isoformat(),
                cutoff=cutoff.astimezone(g.ZONE).isoformat(),url=url,receipt=receipt,status="no timely gauge response")
    if receipt["ok"] and datetime.fromisoformat(receipt["receipt"])<issue:
        obs={}
        for r in json.loads(raw.read_bytes())["data"]["records"]:
            t=datetime.fromisoformat(r["orig_winter_date"]).replace(tzinfo=STANDARD)
            mm=r["Rain_1_min"]
            if r["sid"]!="299" or t>datetime.fromisoformat(receipt["receipt"]):raise ValueError("Invalid gauge timestamp or station")
            if mm is None:continue
            if not math.isfinite(mm) or mm<0 or (t in obs and obs[t]!=mm):raise ValueError("Invalid gauge value")
            obs[t]=mm
        recent=[obs.get(cutoff-i*g.MINUTE) for i in range(60)]
        earlier=[obs[cutoff-i*g.MINUTE] for i in range(60,420) if cutoff-i*g.MINUTE in obs]
        result.update(recent_known=sum(v is not None for v in recent),prior_known=len(earlier),prior_wet=sum(v>0 for v in earlier),
                      status="incomplete source history")
        if None not in recent and len(earlier)>=342:
            model=R/"23-persistence"; base=(model/"elapsed-lock.json").read_bytes(); long=(model/"memory-lock.json").read_bytes()
            spec=json.loads(long)
            if spec["hours"]!=6:raise ValueError("Unsupported history length")
            tips=np.flatnonzero(np.array(recent)>0)
            p=float(prediction(np.array([tips[0] if len(tips) else 60]),np.array([len(tips)]),json.loads(base)["50"])[0])
            extra=np.log1p(100*result["prior_wet"]/len(earlier))
            result.update(status="issued",recent_wet=len(tips),base=p,memory=float(expit(logit(p)+spec["coef"]*extra)),
                          locks={k:sha256(v).hexdigest() for k,v in (("elapsed",base),("memory",long))})
    store_once(dest,result,issue)

def report():
    issues=[]
    now=datetime.now(UTC)
    obs=verification_readings(now)
    for p in sorted((HERE/"work/field").glob("*/issue.json")):
        r=json.loads(p.read_text())
        if datetime.fromisoformat(r["recorded_at"])>=datetime.fromisoformat(r["issue"]):raise ValueError("Late issue")
        if r["receipt"]["ok"] and sha256((p.parent/"raw.json").read_bytes()).hexdigest()!=r["receipt"]["sha256"]:raise ValueError("Changed source")
        target=datetime.fromisoformat(r["target"])
        if r["status"]=="issued" and target<=now and target in obs:
            mm,receipt=obs[target]
            r["verification"]=dict(measured_mm=mm,receipt=receipt,
                                   brier={k:(r[k]-int(mm>0))**2 for k in ("base","memory")})
        issues.append(r)
    (HERE/"long-receipt.json").write_text(json.dumps(issues,indent=2)+"\n")

if __name__=="__main__":
    if sys.argv[1:] not in ([],["--verify-only"]):raise ValueError("Expected --verify-only or no arguments")
    if not sys.argv[1:]:capture()
    report()
