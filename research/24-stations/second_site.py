"""Evaluate delayed rain at Ashdod Port on exact coastal gauge targets."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timedelta,timezone
from hashlib import sha256
import json
from pathlib import Path
import subprocess

import numpy as np
from scipy.special import expit,logit

import neighbor as n

HERE=Path(__file__).resolve().parent
CACHE=HERE/"work/second-site"
SOURCE="https://ims.gov.il/en/envista_station_all_data_time_range/124/Rain/"
META="https://ims.gov.il/he/node/187"
ARMS=("unchanged","dry_hit30","dry_mm30","dry_hit60","dry_recent_pulse")

def origin(year):
    if year=="2021":return datetime(2021,1,4,tzinfo=n.g.ZONE)
    if year=="2022fall":return datetime(2022,11,7,tzinfo=n.g.ZONE)
    if year in ("2023fall","2026fall"):return n.station_bounds(year)[0]
    return n.origin(year)


def retrieve(year):
    start=origin(year);end=start+timedelta(weeks=8,minutes=60 if year in ("2023fall","2026fall") else 0)
    name=year+"-aligned" if year in ("2023fall","2026fall") else year
    dest=CACHE/f"{name}.json";CACHE.mkdir(parents=True,exist_ok=True)
    if not dest.exists():
        url=SOURCE+f"{start:%Y%m%d%H%M}/{end:%Y%m%d%H%M}/1/W/C/M/W"
        data=subprocess.check_output(["curl","-fsSL","--compressed","--retry","2","--connect-timeout","8","--max-time","40",url])
        rec=json.loads(data)["data"]["records"]
        if not rec or any(r["sid"]!="124" or r["sname"]!="Ashdod Port" for r in rec):raise ValueError("Unexpected station")
        tmp=dest.with_suffix(".part");tmp.write_bytes(data);tmp.replace(dest)
    records=json.loads(dest.read_bytes())["data"]["records"]; series=np.full(1+int((end-start)/timedelta(minutes=10)),np.nan);seen=set()
    for r in records:
        t=datetime.strptime(r["date_for_sort"],"%Y%m%d%H%M").replace(tzinfo=timezone(timedelta(hours=2)))
        idx=int((t-start)/n.MINUTE)
        if r["sid"]!="124" or r["sname"]!="Ashdod Port" or idx%10 or not 0<=idx//10<len(series) or idx in seen:raise ValueError("Bad record")
        seen.add(idx)
        if r["Rain"] in (None,"-"):continue
        mm=float(r["Rain"])
        if not np.isfinite(mm) or mm<0:raise ValueError("Invalid rain total")
        series[idx//10]=mm
    return series,sha256(dest.read_bytes()).hexdigest()

def coast_panel(year,step):
    start=origin(year);minutes=56*1440+(60 if year in ("2023fall","2026fall") else 0);raw=n.coastal(year)
    if len(raw)!=minutes:raise ValueError("Incomplete coastal calendar")
    from long_memory import vectors
    rows,extra=vectors(raw,start.date().toordinal(),step)
    target=np.arange(110,minutes,step);end=target-50
    counts=np.r_[0,np.cumsum(np.isfinite(raw))]
    use=(counts[end+1]-counts[end-59]==60)&np.isfinite(raw[target]);target=target[use]
    if len(target)!=len(rows) or not (rows[:,-1]==(raw[target]>0)).all():raise ValueError("Target sample mismatch")
    if year in ("2023fall","2026fall"):
        rows[:,0]=[(start+int(t)*n.MINUTE).astimezone(n.g.ZONE).date().toordinal() for t in target]
    p=n.prediction(rows[:,1],rows[:,2],n.BASE)
    memory=expit(logit(p)+n.MEMORY["coef"]*extra[360])
    return dict(rows=rows,p=p,memory=memory,local=target,dry=rows[:,2]==0)

def panel(year,step=10,additional_station_delay=0):
    # Reuse the identical target clock, coastal reference and delay of the inland comparison.
    v=coast_panel(year,step)
    rain,digest=retrieve(year)
    idx=(v["local"]-50-additional_station_delay)//10
    positions=idx[:,None]-np.arange(6)
    aligned=np.where(positions>=0,rain[np.maximum(positions,0)],np.nan)
    ok30=np.isfinite(aligned[:,:3]).all(axis=1);ok60=np.isfinite(aligned).all(axis=1)
    first=np.nansum(aligned[:,:3],axis=1);prev=np.nansum(aligned[:,3:],axis=1)
    dry=v["dry"]
    x=dict(unchanged=np.zeros(len(first)),dry_hit30=dry*ok30*(first>0),
           dry_mm30=dry*ok30*np.log1p(first),dry_hit60=dry*ok60*((first+prev)>0),
           dry_recent_pulse=dry*ok60*np.maximum(0,np.log1p(first)-np.log1p(prev)))
    return dict(**{k:v[k] for k in ("p","rows","dry","memory","local")}, x={k:a[:,None] for k,a in x.items()},
                recent=first,valid30=ok30,valid60=ok60,sha=digest)

def freeze(v):
    rows=v["rows"];days=rows[:,0]-n.origin("2025").date().toordinal();y=rows[:,-1]
    cv={k:np.full(len(y),np.nan) for k in ARMS}
    for first in range(0,56,14):
        a=(days<first-1)|(days>=first+15);b=(days>=first)&(days<first+14)
        model=dict(family=n.BASE["family"],coef=n.coast_fit(rows[a],n.BASE["family"]))
        p=n.prediction(rows[:,1],rows[:,2],model)
        for arm in ARMS:
            x=v["x"][arm];beta=n.fit(p[a],x[a],y[a],"nll") if arm!="unchanged" else [0.]
            cv[arm][b]=expit(logit(p[b])+x[b]@beta)
    if any(not np.isfinite(q).all() for q in cv.values()):raise ValueError("Unscored origin")
    cv={k:float(np.mean((q-y)**2)) for k,q in cv.items()}
    winner=min(cv,key=cv.__getitem__)
    alt=min(ARMS[1:],key=cv.__getitem__)
    def params(k):return dict(arm=k,coef=n.fit(v["p"],v["x"][k],y,"nll") if k!="unchanged" else [0.])
    model=dict(selected=params(winner),best_station=params(alt),cv=cv,n=len(y),wet=int(y.sum()),source=SOURCE,
               metadata=META,position=[31.8342,34.6377],coast_position=n.COAST,training_sha=v["sha"],cutoff_minutes_before_issue=35,
               target_minutes_after_issue=15,development_augmentation="all one-minute target phases")
    path=HERE/"second-site-lock.json";text=json.dumps(model,indent=2)+"\n"
    if path.exists() and path.read_text()!=text:raise ValueError("Changed model")
    path.write_text(text);return model

def cases(v,m):
    q=expit(logit(v["p"])+v["x"][m["arm"]]@m["coef"])
    groups=dict(all=np.ones(len(q),bool),dry=v["dry"],recent_ashdod_rain_with_dry_coast=v["dry"]&v["valid30"]&(v["recent"]>0))
    return {k:(v["rows"][keep],q[keep],v["p"][keep],v["memory"][keep]) for k,keep in groups.items()}

def run():
    lock=freeze(panel("2025",1));years=("2023","2024","2026")
    with ThreadPoolExecutor(2) as pool:list(pool.map(retrieve,years))
    vs={k:panel(k) for k in years}
    out={}
    for name in ("selected","best_station"):
        paired={k:cases(v,lock[name]) for k,v in vs.items()}
        out[name]={k:{grp:n.metrics([part]) for grp,part in groups.items()} for k,groups in paired.items()}
        out[name]["pooled_2023_24"]={grp:n.metrics([paired[k][grp] for k in years[:2]]) for grp in paired["2023"]}
    out["coverage"]={k:dict(eligible=len(v["p"]),available_30=int(v["valid30"].sum()),available_60=int(v["valid60"].sum()),sha256=v["sha"]) for k,v in vs.items()}
    (HERE/"second-site-scores.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")

def live():
    from datetime import UTC,timezone
    import sys
    sys.path.insert(0,str(n.PREV))
    from backup_shadow import gather,store_once
    now=datetime.now(UTC)
    issue=now.replace(second=0,microsecond=0)+(5-now.minute%5)*n.MINUTE
    cutoff=issue-35*n.MINUTE
    tag=issue.strftime("%Y%m%dT%H%MZ")
    dest=CACHE/(tag+"-issue.json")
    if dest.exists():return
    body=CACHE/(tag+"-live.json");start=now-timedelta(hours=4)
    url=SOURCE+f"{start.astimezone(n.g.ZONE):%Y%m%d%H%M}/{now.astimezone(n.g.ZONE):%Y%m%d%H%M}/1/W/C/M/W"
    proc=subprocess.run(["curl","-sSL","--compressed","--max-time","18","--output",str(body),"--write-out","%{http_code}",url],text=True,capture_output=True)
    when=datetime.now(UTC);ok=proc.returncode==0 and proc.stdout=="200"
    record=dict(issue=issue.astimezone(n.g.ZONE).isoformat(),target=(issue+15*n.MINUTE).astimezone(n.g.ZONE).isoformat(),
                cutoff=cutoff.astimezone(n.g.ZONE).isoformat(),url=url,asked=now.isoformat(),received=when.isoformat(),
                http=proc.stdout,exit_code=proc.returncode,status="unavailable station",error=proc.stderr)
    if ok:
        record["sha256"]=sha256(body.read_bytes()).hexdigest()
        obs={}
        for r in json.loads(body.read_bytes())["data"]["records"]:
            if r["sid"]!="124" or r["sname"]!="Ashdod Port":raise ValueError("Wrong live gauge")
            if r["Rain"] in (None,"-"):continue
            t=datetime.strptime(r["date_for_sort"],"%Y%m%d%H%M").replace(tzinfo=timezone(timedelta(hours=2)))
            mm=float(r["Rain"])
            if mm<0 or not np.isfinite(mm) or t>when:raise ValueError("Invalid live rain")
            obs[t]=mm
        coast,sources=gather(when)
        end=cutoff-timedelta(minutes=cutoff.minute%10)
        keys=[end-j*10*n.MINUTE for j in range(6)];ck=[cutoff-j*n.MINUTE for j in range(60)]
        record.update(latest=max(obs).astimezone(n.g.ZONE).isoformat() if obs else None,latest_age_minutes=(when-max(obs))/n.MINUTE if obs else None,
                      available_last_six=sum(t in obs for t in keys),available_coastal_hour=sum(t in coast for t in ck))
        if all(k in obs for k in keys) and all(k in coast for k in ck):
            local=np.asarray([coast[k][0] for k in ck]);tips=np.flatnonzero(local>0)
            p=float(n.prediction(np.array([tips[0] if len(tips) else 60]),np.array([len(tips)]),n.BASE)[0])
            spec=json.loads((HERE/"second-site-lock.json").read_text())["selected"]
            if spec["arm"]!="dry_hit60":raise ValueError("Unexpected frozen arm")
            rain=sum(obs[k] for k in keys);q=float(expit(logit(p)+(len(tips)==0 and rain>0)*spec["coef"][0]))
            record.update(status="issued",coastal_base=p,ashdod=q,coast_rainy_minutes=len(tips),ashdod_mm=rain,
                          coast_sources={stem:sources[stem] for stem in sorted({coast[k][1] for k in ck})},
                          lock_sha256=sha256((HERE/"second-site-lock.json").read_bytes()).hexdigest())
    store_once(dest,record,issue)

def fresh(year="2022"):
    lock=json.loads((HERE/"second-site-lock.json").read_text())
    v=panel(year);dest=HERE/"second-site-scores.json";out=json.loads(dest.read_text())
    for name in ("selected","best_station"):
        out[name][year]={k:n.metrics([a]) for k,a in cases(v,lock[name]).items()}
    out["coverage"][year]=dict(eligible=len(v["p"]),available_30=int(v["valid30"].sum()),available_60=int(v["valid60"].sum()),sha256=v["sha"])
    if year in ("2021","2022fall","2023fall","2026fall"):
        older=panel(year,additional_station_delay=20)
        out["station_delay_55"][year]={k:n.metrics([a]) for k,a in cases(older,lock["selected"]).items()}
    dest.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")

def delayed():
    lock=json.loads((HERE/"second-site-lock.json").read_text())
    if lock["selected"]["arm"]!="dry_hit60":raise ValueError("Expected dry_hit60")
    grouped={year:cases(panel(year,additional_station_delay=20),lock["selected"]) for year in ("2022","2023","2024","2026")}
    out={year:{k:n.metrics([p]) for k,p in v.items()} for year,v in grouped.items()}
    out["pooled_2023_24"]={k:n.metrics([grouped[y][k] for y in ("2023","2024")]) for k in grouped["2023"]}
    dest=HERE/"second-site-scores.json";r=json.loads(dest.read_text());r["station_delay_55"]=out
    dest.write_text(json.dumps(r,indent=2,allow_nan=False)+"\n")

def older_receipt():
    from datetime import UTC,timezone
    import sys
    sys.path.insert(0,str(n.PREV))
    from backup_shadow import gather,store_once
    current=datetime.now(UTC)
    issue=current.replace(second=0,microsecond=0)+(5-current.minute%5)*n.MINUTE
    tag=issue.strftime("%Y%m%dT%H%MZ")
    src=CACHE/(tag+"-issue.json");dest=CACHE/(tag+"-55m.json")
    if dest.exists():return
    r=json.loads(src.read_text());raw=(CACHE/(tag+"-live.json")).read_bytes()
    if sha256(raw).hexdigest()!=r["sha256"] or datetime.fromisoformat(r["received"])>=current:raise ValueError("Invalid station receipt")
    data={datetime.strptime(x["date_for_sort"],"%Y%m%d%H%M").replace(tzinfo=timezone(timedelta(hours=2))):float(x["Rain"]) for x in json.loads(raw)["data"]["records"] if x["Rain"] not in ("-",None)}
    cutoff=issue-35*n.MINUTE;remote=issue-55*n.MINUTE;end=remote-timedelta(minutes=remote.minute%10)
    times=[end-j*10*n.MINUTE for j in range(6)];coast,sources=gather(current);recent=[cutoff-j*n.MINUTE for j in range(60)]
    out=dict(issue=r["issue"],target=r["target"],ashdod_cutoff=remote.isoformat(),ashdod_source=src.name,station_sha256=r["sha256"],available=sum(t in data for t in times),status="unavailable")
    if all(t in data for t in times) and all(t in coast for t in recent):
        tips=np.flatnonzero(np.asarray([coast[t][0] for t in recent])>0)
        p=float(n.prediction(np.array([tips[0] if len(tips) else 60]),np.array([len(tips)]),n.BASE)[0])
        lock=(HERE/"second-site-lock.json").read_bytes();spec=json.loads(lock)["selected"]
        if spec["arm"]!="dry_hit60":raise ValueError("Unsupported arm")
        total=sum(data[t] for t in times);q=float(expit(logit(p)+(len(tips)==0 and total>0)*spec["coef"][0]))
        out.update(status="issued",ashdod_mm=total,coastal_base=p,exploratory_55m=q,coast_wet_minutes=len(tips),
                   coast_receipts={stem:sources[stem] for stem in sorted({coast[k][1] for k in recent})},lock_sha256=sha256(lock).hexdigest())
    store_once(dest,out,issue)

def verify_issues():
    from datetime import UTC
    import sys
    sys.path.insert(0,str(n.PREV))
    from backup_shadow import gather
    now=datetime.now(UTC);truth,sources=gather(now);summary=[]
    for path in sorted([*CACHE.glob("*-issue.json"),*CACHE.glob("*-55m.json")]):
        r=json.loads(path.read_text())
        t=datetime.fromisoformat(r["target"]);issue=datetime.fromisoformat(r["issue"])
        if datetime.fromisoformat(r["recorded_at"])>=issue or t!=issue+15*n.MINUTE:raise ValueError("Invalid archived issue")
        entry=dict(receipt=path.name,status=r["status"],target=r["target"])
        if r["status"]=="issued":
            key="exploratory_55m" if path.name.endswith("-55m.json") else "ashdod"
            entry.update(p=r[key],coastal_base=r["coastal_base"])
            if t in truth:
                mm,stem=truth[t];entry.update(mm=mm,brier=(r[key]-int(mm>0))**2,base_brier=(r["coastal_base"]-int(mm>0))**2,verification=sources[stem])
        summary.append(entry)
    dest=HERE/"second-site-scores.json";out=json.loads(dest.read_text());out["prospective"]=summary
    dest.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")

def timing():
    lock=json.loads((HERE/"second-site-lock.json").read_text())["selected"]
    results={}
    for year in ("2022","2022fall","2023","2024","2026"):
        v=panel(year);y=v["rows"][:,-1];coast=n.coastal(year)
        q=expit(logit(v["p"])+v["x"][lock["arm"]]@lock["coef"])
        changed=np.abs(q-v["p"])>1e-10
        delta=(v["p"]-y)**2-(q-y)**2
        day=v["rows"][:,0].astype(int)
        days={datetime.fromordinal(int(d)).date().isoformat():dict(n=int(np.sum(changed&(day==d))),
            wet=int(y[changed&(day==d)].sum()),brier_gain_sum=float(delta[changed&(day==d)].sum()))
              for d in np.unique(day[changed])}
        nearby={}
        for radius in (5,15,30,60):
            selected=[t for t in v["local"][changed&(y==0)] if t-radius>=0 and t+radius<len(coast) and np.isfinite(coast[t-radius:t+radius+1]).all()]
            nearby[radius]=dict(known=len(selected),rain_within=int(sum(np.any(coast[t-radius:t+radius+1]>0) for t in selected)))
        results[year]=dict(days=days,largest_error_day=min(days,key=lambda d:days[d]["brier_gain_sum"]) if days else None,
                           false_alarm_nearby=nearby)
    dest=HERE/"second-site-scores.json";out=json.loads(dest.read_text());out["error_analysis"]=results
    dest.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")

def seasonal():
    lock=json.loads((HERE/"second-site-lock.json").read_text())["selected"]
    dest=HERE/"second-site-scores.json";out=json.loads(dest.read_text());groups={}
    for key,years in (("winter",("2022","2023","2024")),("autumn",("2022fall","2023fall")),("autumn_three",("2022fall","2023fall","2026fall"))):
        parts=[cases(panel(year),lock) for year in years]
        groups[key]={k:n.metrics([v[k] for v in parts]) for k in parts[0]}
    out["seasonal"]=groups
    dest.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")

if __name__=="__main__":
    import sys
    if sys.argv[1:]==["live"]:live()
    elif sys.argv[1:]==["fresh"]:fresh()
    elif sys.argv[1:]==["fresh2021"]:fresh("2021")
    elif sys.argv[1:]==["freshfall"]:fresh("2022fall")
    elif sys.argv[1:]==["freshfall2023"]:fresh("2023fall")
    elif sys.argv[1:]==["freshfall2026"]:fresh("2026fall")
    elif sys.argv[1:]==["delayed"]:delayed()
    elif sys.argv[1:]==["older-receipt"]:older_receipt()
    elif sys.argv[1:]==["verify"]:verify_issues()
    elif sys.argv[1:]==["timing"]:timing()
    elif sys.argv[1:]==["seasonal"]:seasonal()
    elif not sys.argv[1:]:run()
    else:raise ValueError("Unexpected argument")
