"""Collect the frozen sample and score growth, live radar, and weather-block without refitting."""
import csv
from collections import Counter,defaultdict
from datetime import UTC,datetime,timedelta,timezone
from hashlib import sha256
import gzip,json,math,subprocess,sys
from pathlib import Path
from zoneinfo import ZoneInfo

HERE=Path(__file__).resolve().parent
R=HERE.parents[1]
LOCAL=ZoneInfo("Asia/Jerusalem")
WINTER=timezone(timedelta(hours=2));MIN=timedelta(minutes=1)
reg=json.loads((HERE/"protocol.json").read_bytes())
for key,h in reg["rule"]["sources"].items():
    if sha256((R/key).read_bytes()).hexdigest()!=h:raise ValueError("Registered lock changed")
START=datetime.fromisoformat(reg["winner"]).replace(tzinfo=LOCAL)
END=START+timedelta(days=28)

def packet(source,suffix,url):
    folder=HERE/"cache"/source;folder.mkdir(parents=True,exist_ok=True)
    path=folder/(suffix+".json.gz")
    if not path.exists():
        raw=subprocess.check_output(["curl","-fsSL","--compressed","--connect-timeout","12","--max-time","50","--retry","4",url])
        rows=json.loads(raw)["data"]["records"]
        if not rows:raise ValueError(f"Empty {url}")
        part=path.with_suffix(".part");part.write_bytes(gzip.compress(raw,mtime=0));part.replace(path)
    return path

def gauge():
    from observations import load_minutes
    hashes={}
    for i in range(4):
        a,b=[(START+timedelta(weeks=j)).astimezone(WINTER) for j in (i,i+1)]
        tag=f"{a:%Y%m%d%H%M}-{b:%Y%m%d%H%M}"
        path=packet("gauge","minute-"+tag,"https://ims.gov.il/en/envista_station_data_time_range/299/Rain_1_min/"+tag.replace("-","/")+"/1/W/C/M/W")
        hashes[path.name]=sha256(path.read_bytes()).hexdigest()
    obs=load_minutes(cache=HERE/"cache/gauge")
    a,b=START.astimezone(WINTER),END.astimezone(WINTER)+MIN
    tag=f"{a:%Y%m%d%H%M}-{b:%Y%m%d%H%M}"
    totals_path=packet("totals","totals-"+tag,"https://ims.gov.il/en/envista_station_all_data_time_range/178/Rain/"+tag.replace("-","/")+"/1/W/C/M/W")
    hashes[totals_path.name]=sha256(totals_path.read_bytes()).hexdigest()
    totals={}
    for r in json.load(gzip.open(totals_path,"rt"))["data"]["records"]:
        if r["sid"]!="178":raise ValueError("Unexpected totals channel")
        if r["Rain"] in (None,"-"):continue
        t=datetime.strptime(r["date_for_sort"],"%Y%m%d%H%M").replace(tzinfo=WINTER)
        q=float(r["Rain"])
        if q<0 or not math.isfinite(q) or t in totals and totals[t]!=q:raise ValueError("Invalid aggregate")
        totals[t]=q
    counts=Counter()
    t=START.astimezone(UTC)+10*MIN
    while t<=END.astimezone(UTC):
        stamps=[t-i*MIN for i in range(10)]
        if t not in totals:counts["missing_total"]+=1
        elif not math.isclose(sum(obs[k] for k in stamps if k in obs),totals[t],abs_tol=1e-6):
            counts["mismatch"]+=1
            for k in stamps:obs.pop(k,None)
        else:
            counts["matched"]+=1
            for k in stamps:
                if k not in obs:counts["resolved_dry"]+=1;obs[k]=0.
        t+=10*MIN
    return obs,dict(intervals=counts,hashes=hashes)

def sample(obs):
    daily=defaultdict(list);planned=0;clock_excluded=0
    issue=START.astimezone(UTC)+25*MIN
    while issue+15*MIN<END.astimezone(UTC):
        planned+=1
        t=issue+15*MIN;day=t.astimezone(LOCAL).date().isoformat()
        clocks=[(issue-i*MIN).astimezone(LOCAL) for i in (25,20,15,10)]
        if any(v.replace(fold=0).utcoffset()!=v.replace(fold=1).utcoffset() for v in clocks):
            clock_excluded+=1
        elif t in obs:
            frames=[(issue-i*MIN).astimezone(LOCAL).strftime("%Y%m%d%H%M") for i in (25,20,15,10)]
            daily[day].append(dict(issue=issue.isoformat(),target=t.isoformat(),day=day,scan=frames[-1],frames=frames,y=int(obs[t]>0)))
        issue+=5*MIN
    selected=[]
    for group in daily.values():
        wet=[r for r in group if r["y"]];dry=[r for r in group if not r["y"]]
        for r in wet:r["w"]=1
        take=math.ceil(len(dry)/30)
        subset=sorted(dry,key=lambda r:sha256(("new-30/"+r["issue"]).encode()).digest())[:take]
        for r in subset:r["w"]=len(dry)/take
        selected+=wet+subset
    wet=[r for r in selected if r["y"]]
    return sorted(selected,key=lambda r:r["issue"]),dict(planned=planned,clock_excluded=clock_excluded,known=sum(map(len,daily.values())),wet=len(wet),wet_dates=sorted({r["day"] for r in wet}))

def collect():
    sys.path.insert(0,str(R/"29-fallback/spring"));import spring_transfer as base
    base.HERE=HERE;base.START=START.astimezone(UTC);base.END=END.astimezone(UTC)
    obs,truth=gauge();rows,stats=sample(obs);truth.update(stats,selected=len(rows))
    (HERE/"gauge.json").write_text(json.dumps(truth,indent=2)+"\n")
    print("gauge",stats,"selected",len(rows),flush=True)
    status=base.capture({k for r in rows for k in r["frames"]})
    for r in rows:
        missing=sorted({status[k]["status"] for k in r["frames"]}-{"ok"})
        r["status"]=",".join(missing) or "ok"
        if missing:continue
        v=base.winter.point(tuple(base.radar.ROOT/(k+".png") for k in r["frames"]))
        r.update(growth=v[4],live=v[3],lag5=v[5],horizon=15)
    (HERE/"cases.json").write_text(json.dumps(rows,allow_nan=False)+"\n")
    print("sample status",Counter(r["status"] for r in rows),flush=True)
def score():
    sys.path.insert(0,str(R/"14-dense"));import storm
    obs,_=gauge()
    rows=[r for r in json.loads((HERE/"cases.json").read_bytes()) if r["status"]=="ok"]
    if rows:
        lock=json.loads((R/"14-dense/lock.json").read_bytes())
        met=storm.evaluate(rows,obs,lock,(START.date().isoformat(),END.date().isoformat()))
        import numpy as np
        growth=storm.g.base(rows,"finalist");live=storm.g.base(rows,"reference")
        blocks=np.zeros((14,4));matched=[]
        for p,q,r in zip(growth,live,rows):
            day=(datetime.fromisoformat(r["day"]).date()-START.date()).days
            blocks[day//2]+=r["w"]*np.array([1,(q-r["y"])**2,(q-r["y"])**2,(p-r["y"])**2])
            matched.append(dict(target=r["target"],day=r["day"],y=r["y"],w=r["w"],growth=float(p),live=float(q)))
        met["growth_vs_live"]=storm.g.gain_intervals([blocks])["reference"]
        met["wet_dates"]=sorted({r["day"] for r in rows if r["y"]})
        met["matched_days"]=len({r["day"] for r in rows})
        (HERE/"matched.json").write_text(json.dumps(matched,allow_nan=False)+"\n")
    else:met=dict(n=0)
    (HERE/"scores.json").write_text(json.dumps(met,indent=2,allow_nan=False)+"\n");print(str(met)[:3000])
if __name__=="__main__":
    if sys.argv[1:]==["--score"]:score()
    else:
        collect();subprocess.run([sys.executable,__file__,"--score"],check=True)
