"""Test whether delayed inland rain adds information to a coastal gauge-only nowcast."""
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timedelta, timezone
import gzip
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

HERE = Path(__file__).resolve().parent
PREV = HERE.parent / "23-persistence"
sys.path.insert(0, str(PREV))
from elapsed import compare, data, fit as coast_fit, g, prediction
from gauge_backup import station_archive
from reconcile import reconstruct

CACHE = HERE/"work/neighbor"
START = {"2026fall":"2026-10-12","2023fall":"2023-10-02","2022fall":"2022-11-07","2021":"2021-01-04","2022":"2022-01-03","2025":"2025-01-05","2024":"2024-01-01","2023":"2023-01-02","2026":"2026-01-19"}
WEEKS = 8
ARMS = ("unchanged","rain30","dry_rain30","split_rain30","dry_pulse","dry_toward_coast")
BASE = json.loads((PREV/"elapsed-lock.json").read_text())["50"]
MEMORY = json.loads((PREV/"memory-lock.json").read_text())
MINUTE = timedelta(minutes=1)
SOURCE = "https://ims.gov.il/en/envista_station_all_data_time_range/54/Rain&WD&WS/"
COAST = (32.058,34.759)
BET_DAGAN = (32.0073,34.8138)


STANDARD=timezone(timedelta(hours=2))


def station_bounds(year):
    begin=datetime.fromisoformat(START[year]).replace(tzinfo=g.ZONE)
    end=begin+timedelta(weeks=WEEKS)
    return begin.astimezone(STANDARD),end.astimezone(STANDARD)


def origin(year):
    return station_bounds(year)[0]


def span(year):
    a,b=station_bounds(year)
    return int((b-a)/MINUTE)


def acquire(year):
    folder=CACHE;folder.mkdir(parents=True,exist_ok=True)
    path=folder/(year+".json")
    if not path.exists():
        start,end=station_bounds(year)
        url=SOURCE+f"{start:%Y%m%d%H%M}/{end:%Y%m%d%H%M}/1/W/C/M/W"
        payload=subprocess.check_output(["curl","-fsSL","--compressed","--connect-timeout","6","--max-time","45","--retry","3",url])
        rows=json.loads(payload)["data"]["records"]
        if not rows or any(r["sid"]!="54" or r["sname"]!="Bet Dagan" for r in rows):
            raise ValueError("Unexpected archive response")
        tmp=path.with_suffix(".part");tmp.write_bytes(payload);tmp.replace(path)
    return path


def coastal(year):
    if year in {"2024","2025"}:
        return data(year)[0]
    if year=="2021":
        with gzip.open(HERE/"work/2021/minutes.csv.gz","rt") as stream:
            obs={datetime.fromisoformat(r["time"]):float(r["mm"]) for r in csv.DictReader(stream) if r["mm"]!=""}
    elif year in ("2022","2022fall","2023","2023fall","2026fall"):
        base=PREV/"work/2023" if year=="2023" else CACHE/(year+"-coast")
        sparse=g.load_minutes(cache=base/"cache/gauge")
        obs,_=reconstruct(origin(year),span(year),sparse,base/"ten-minute")
    else:
        obs=station_archive("16-forward")
    return np.array([obs.get(origin(year)+i*MINUTE,np.nan) for i in range(span(year))])


def parse_station(year):
    file=acquire(year);records=json.loads(file.read_bytes())["data"]["records"];start=origin(year)
    values=np.full((span(year)//10+1,3),np.nan);seen=set()
    for record in records:
        when=datetime.strptime(record["date_for_sort"],"%Y%m%d%H%M").replace(tzinfo=STANDARD)
        step=int((when-start)/MINUTE)
        if step%10 or not 0<=step//10<len(values) or step in seen:raise ValueError("Bad or duplicate station timestamp")
        if record["sid"]!="54" or record["sname"]!="Bet Dagan":raise ValueError("Station identity")
        seen.add(step)
        for j,k in enumerate(("Rain","WD","WS")):
            raw=record[k]
            if raw in (None,"-"):continue
            value=float(raw)
            if not np.isfinite(value) or value<0 or k=="WD" and value>360:raise ValueError(f"Invalid {k}: {raw}")
            values[step//10,j]=value
    return values,sha256(file.read_bytes()).hexdigest()


def panel(year,step=10):
    vals=coastal(year);station,digest=parse_station(year)
    ok=np.r_[0,np.cumsum(np.isfinite(vals))]
    rains=np.r_[0,np.cumsum(vals>0)]
    target=np.arange(110,len(vals),step)
    cutoff=target-50
    use=(ok[cutoff+1]-ok[cutoff-59]==60)&np.isfinite(vals[target])
    target,cutoff=target[use],cutoff[use]
    tips=rains[cutoff+1]-rains[cutoff-59]
    last=np.maximum.accumulate(np.where(vals>0,np.arange(len(vals)),-9999))
    rows=np.column_stack(([ (origin(year)+int(i)*MINUTE).astimezone(g.ZONE).date().toordinal() for i in target ],np.minimum(60,cutoff-last[cutoff]),tips,(vals[target]>0).astype(int)))
    feature_times=cutoff[:,None]//10-np.arange(3)
    rain=station[feature_times,0]
    valid=np.isfinite(rain).all(axis=1)
    wet30=valid & (np.nansum(rain,axis=1)>0)
    dry=tips==0
    pulse=np.log1p(np.nansum(rain,axis=1))*valid
    wd,ws=station[cutoff//10,1],station[cutoff//10,2]
    dx=(COAST[1]-BET_DAGAN[1])*np.cos(np.deg2rad((COAST[0]+BET_DAGAN[0])/2))
    bearing=np.arctan2(dx,COAST[0]-BET_DAGAN[0])
    aligned=(ws>=1)&(np.cos(np.deg2rad(wd+180)-bearing)>.5)
    single=lambda a:a.astype(float)[:,None]
    designs=dict(unchanged=single(np.zeros(len(rows))),rain30=single(wet30),
                 dry_rain30=single(wet30&dry),split_rain30=np.column_stack((wet30&dry,wet30&~dry)).astype(float),
                 dry_pulse=single(pulse*dry),dry_toward_coast=single(dry&wet30&aligned))
    window=int(MEMORY["hours"]*60);right=cutoff-59;left=np.maximum(0,right-window)
    n=ok[right]-ok[left];k=rains[right]-rains[left]
    x=np.where(n>=.95*window,np.log1p(100*k/np.maximum(n,1)),0.)
    p=prediction(rows[:,1],rows[:,2],BASE)
    pm=expit(logit(p)+MEMORY["coef"]*x)
    return dict(rows=rows,design=designs,p=p,memory=pm,dry=dry,valid=valid,local=target,wet30=wet30,
                rain=np.where(valid,np.nansum(rain,axis=1),np.nan),aligned=aligned,sha256=digest)


def fit(p,x,y,objective_name="brier"):
    def objective(b):
        q=expit(logit(p)+x@b);e=q-y
        if objective_name=="nll":
            z=logit(p)+x@b
            return np.mean(np.logaddexp(0,z)-y*z)+.0001*(b@b), x.T@e/len(y)+.0002*b
        return np.mean(e**2)+.0001*(b@b), x.T@(2*e*q*(1-q))/len(y)+.0002*b
    r=minimize(objective,np.zeros(x.shape[1]),method="L-BFGS-B",jac=True,bounds=[(0,3)]*x.shape[1],options=dict(ftol=1e-14,gtol=1e-10))
    if not r.success:raise ValueError(r.message)
    return r.x.tolist()


def train(v,objective_name="brier"):
    rows=v["rows"];days=rows[:,0]-origin("2025").date().toordinal();y=rows[:,-1];oof={k:np.full(len(y),np.nan) for k in ARMS}
    for first in range(0,56,14):
        tr=(days<first-1)|(days>=first+15); va=(days>=first)&(days<first+14)
        local=dict(family=BASE["family"],coef=coast_fit(rows[tr],BASE["family"]))
        p=prediction(rows[:,1],rows[:,2],local)
        for k,x in v["design"].items():
            b=fit(p[tr],x[tr],y[tr],objective_name)
            oof[k][va]=expit(logit(p[va])+x[va]@b)
    if any(not np.isfinite(q).all() for q in oof.values()):raise ValueError("Incomplete development folds")
    cv={k:float(np.mean((q-y)**2)) for k,q in oof.items()}
    winner=min(cv,key=cv.__getitem__)
    return dict(arm=winner,coef=fit(v["p"],v["design"][winner],y,objective_name),cv=cv,source=SOURCE,station="54",coordinates=BET_DAGAN,
                local_coordinates=COAST,training_n=len(y),wet=int(y.sum()),station_sha256=v["sha256"],target_lead=15,station_delay_minutes=35)


def assess(v,lock):
    rows=v["rows"];p=v["p"]
    q=expit(logit(p)+v["design"][lock["arm"]]@lock["coef"])
    subsets=dict(all=np.ones(len(p),bool),dry=v["dry"],wet_hour=~v["dry"],inland_rain_dry_coast=v["dry"]&v["wet30"])
    return {k:(rows[s],q[s],p[s],v["memory"][s]) for k,s in subsets.items()}


def metrics(parts):
    if any(not len(r[0]) for r in parts):return None
    m=compare(parts)
    m["vs_six_hour_backup"]=m.pop("vs_constant")
    m["scores"]["six_hour_backup"]=m["scores"].pop("constant")
    m["scores"]["neighbor"]=m["scores"].pop("elapsed")
    m["scores"]["coastal_backup"]=m["scores"].pop("previous")
    m["vs_coastal_backup"]=m.pop("vs_old")
    flat=np.vstack([np.column_stack((rows[:,0],rows[:,-1],q,p)) for rows,q,p,_ in parts])
    changed=abs(flat[:,2]-flat[:,3])>1e-10
    m["changed"]=int(changed.sum());m["changed_wet"]=int(sum(flat[changed,1]))
    return m


def run():
    dev=panel("2025");lock=train(dev);dest=HERE/"neighbor-lock.json"
    text=json.dumps(lock,indent=2)+"\n"
    if dest.exists() and dest.read_text()!=text:raise ValueError("Frozen neighbor fit changed")
    dest.write_text(text)
    years=("2023","2024","2026")
    with ThreadPoolExecutor(2) as pool:list(pool.map(acquire,years))
    collection={k:panel(k) for k in years}
    panels={k:assess(v,lock) for k,v in collection.items()}
    out={k:{name:metrics([part]) for name,part in parts.items()} for k,parts in panels.items()}
    out["winter_2023_2024"]={name:metrics([panels[k][name] for k in years[:2]]) for name in panels["2023"]}
    out["availability"]={k:dict(n=len(v["p"]),station_available=int(v["valid"].sum()),src_sha256=v["sha256"]) for k,v in (collection|{"2025":dev}).items()}
    (HERE/"neighbor-scores.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    with gzip.open(HERE/"neighbor-features.csv.gz","wt",newline="") as stream:
        w=csv.writer(stream);w.writerow(("year","target_local","cutoff_local","y","coast_wet_count","inland_rain30_mm","wind_toward_coast","coastal_probability","neighbor_probability"))
        for year,v in (collection|{"2025":dev}).items():
            q=assess(v,lock)["all"][1]
            for i,t in enumerate(v["local"]):
                stamp=origin(year)+int(t)*MINUTE
                w.writerow((year,stamp.isoformat(),(stamp-50*MINUTE).isoformat(),int(v["rows"][i,-1]),int(v["rows"][i,2]),
                    v["rain"][i] if v["valid"][i] else "",int(v["aligned"][i]),v["p"][i],q[i]))

def augmented():
    dev=panel("2025",step=1)
    lock=train(dev,"nll")
    # Preserve a forced comparator when unchanged wins development.
    arm=min((k for k in ARMS if k!="unchanged"),key=lambda k:lock["cv"][k])
    alternative=dict(arm=arm,coef=fit(dev["p"],dev["design"][arm],dev["rows"][:,-1],"nll"))
    lock["best_station_arm"]=alternative
    loc=CACHE/"augmented-lock.json"
    text=json.dumps(lock,indent=2)+"\n"
    if loc.exists() and loc.read_text()!=text:raise ValueError("Changed augmented lock")
    loc.write_text(text)
    sets={k:panel(k) for k in ("2023","2024","2026")}
    output={}
    for name,model in (("selected",lock),("station_arm",alternative)):
        panels={k:assess(v,model) for k,v in sets.items()}
        output[name]={k:{label:metrics([p]) for label,p in slices.items()} for k,slices in panels.items()}
        output[name]["winter_2023_2024"]={label:metrics([panels[k][label] for k in ("2023","2024")]) for label in panels["2023"]}
    dest=HERE/"neighbor-scores.json"
    out=json.loads(dest.read_text());out["augmented"]=output
    dest.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")


def reuse_recent():
    """Build a common window from existing, independently downloaded IMS responses."""
    year="2026fall";a,b=station_bounds(year);base=CACHE/(year+"-coast")
    minute=base/"cache/gauge";ten=base/"ten-minute"
    minute.mkdir(parents=True,exist_ok=True);ten.mkdir(parents=True,exist_ok=True)
    surface=PREV.parent/"06-fusion/surface/cache"
    point=PREV.parent/"07-point/cache"
    original={}
    min_files=sorted(surface.glob("minute-2026[01][01]*.json.gz"))+sorted((point/"gauge").glob("minute-202611*.json.gz"))
    for source in min_files:
        begin,end=[datetime.strptime(s,"%Y%m%d%H%M").replace(tzinfo=STANDARD) for s in source.name[7:-8].split("-")]
        if not begin<b or end<=a:continue
        dest=minute/source.name
        if not dest.exists():dest.symlink_to(source)
        original[str(source.relative_to(PREV.parent.parent))]=sha256(source.read_bytes()).hexdigest()
    raw={}
    for source in (surface/"202610100000-202611230000.json",point/"weather/2026-11-21-station.json"):
        body=source.read_bytes();original[str(source.relative_to(PREV.parent.parent))]=sha256(body).hexdigest()
        for row in json.loads(body)["data"]["records"]:
            t=datetime.strptime(row["date_for_sort"],"%Y%m%d%H%M").replace(tzinfo=STANDARD)
            if not a<=t<=b or row["sid"] not in ("54","178"):continue
            key=(row["sid"],row["date_for_sort"])
            fields={k:row[k] for k in ("sid","sname","date_for_sort","Rain","WD","WS")}
            if key in raw and raw[key]!=fields:raise ValueError(f"Conflicting cached station data: {key}")
            raw[key]=fields
    absent=[]
    for i in range(0,span(year)+1,10):
        t=a+i*MINUTE;key=t.strftime("%Y%m%d%H%M")
        if any((sid,key) not in raw for sid in ("54","178")):
            if absent and absent[-1][1]+10*MINUTE==t:absent[-1]=(absent[-1][0],t)
            else:absent.append((t,t))
    for left,right in absent:
        tag=f"{left-10*MINUTE:%Y%m%d%H%M}-{right+10*MINUTE:%Y%m%d%H%M}"
        f=base/f"recheck-{tag}.json"
        if not f.exists():
            url="https://ims.gov.il/en/envista_station_all_data_time_range/178&54/Rain&WS&WD/"+tag.replace("-","/")+"/1/W/C/M/W"
            body=subprocess.check_output(["curl","-fsSL","--compressed","--connect-timeout","6","--max-time","40","--retry","2",url])
            json.loads(body)["data"]["records"]
            tmp=f.with_suffix(".part");tmp.write_bytes(body);tmp.replace(f)
        for row in json.loads(f.read_bytes())["data"]["records"]:
            key=(row["sid"],row["date_for_sort"])
            if key[0] not in ("54","178"):raise ValueError("Wrong station in archive recheck")
            fields={k:row[k] for k in ("sid","sname","date_for_sort","Rain","WD","WS")}
            if key in raw and raw[key]!=fields:raise ValueError("Conflicting station recheck")
            raw[key]=fields
        original[str(f.relative_to(PREV.parent.parent))]=sha256(f.read_bytes()).hexdigest()
    for sid in ("54","178"):
        rows=[raw[key] for key in sorted(raw) if key[0]==sid]
        if not rows:raise ValueError(f"No station rows for {sid}")
        body=json.dumps(dict(data=dict(records=rows)),separators=(",",":")).encode()
        if sid=="54":(CACHE/(year+".json")).write_bytes(body)
        else:(ten/"total-cached.json.gz").write_bytes(gzip.compress(body,mtime=0))
    (base/"cached-sources.json").write_text(json.dumps(original,indent=2)+"\n")


def acquire_sparse_coast(year):
    base=CACHE/(year+"-coast");start,end=station_bounds(year)
    def query(job):
        name,sid,route,channel,a,b=job
        folder=base/name;folder.mkdir(parents=True,exist_ok=True)
        prefix="minute" if channel=="Rain_1_min" else "total"
        tag=f"{a:%Y%m%d%H%M}-{b:%Y%m%d%H%M}"
        path=folder/f"{prefix}-{tag}.json.gz"
        if path.exists() or (base/f"empty-{tag}.json.gz").exists():return
        url=f"https://ims.gov.il/en/{route}/{sid}/{channel}/"+tag.replace("-","/")+"/1/W/C/M/W"
        body=subprocess.check_output(["curl","-fsSL","--compressed","--connect-timeout","6","--max-time","40","--retry","3",url])
        records=json.loads(body)["data"]["records"]
        if any(r["sid"]!=sid for r in records):raise ValueError("Wrong coastal station")
        if not records and sid=="178":raise ValueError("Missing independent ten-minute totals")
        # Keep empty wet-only responses away from the minute parser, preserving provenance.
        if not records:path=base/f"empty-{tag}.json.gz"
        tmp=path.with_suffix(".part");tmp.write_bytes(gzip.compress(body,mtime=0));tmp.replace(path)
    jobs=[("ten-minute","178","envista_station_all_data_time_range","Rain",start,end)]
    for i in range(8):
        a=start+timedelta(weeks=i);b=end if i==7 else a+timedelta(weeks=1)
        jobs.append(("cache/gauge","299","envista_station_data_time_range","Rain_1_min",a,b))
    if year=="2026fall":reuse_recent()
    else:
        with ThreadPoolExecutor(2) as pool:list(pool.map(query,jobs))
    sparse=g.load_minutes(cache=base/"cache/gauge")
    obs,stats=reconstruct(start,span(year),sparse,base/"ten-minute")
    with gzip.open(base/"minutes.csv.gz","wt",newline="") as stream:
        w=csv.writer(stream);w.writerow(("time","mm","source"))
        for i in range(span(year)):
            t=start+i*MINUTE
            w.writerow((t.astimezone(g.ZONE).isoformat(),obs[t] if t in obs else "", "minute" if t in sparse else "ten_minute_reconciled" if t in obs else "unknown"))
    return dict(raw_minutes=sum(start<=t<end for t in sparse),raw_wet=sum(x>0 for t,x in sparse.items() if start<=t<end),reconstructed_minutes=sum(start<=t<end for t in obs),reconciliation=stats,
                hashes={str(f.relative_to(base)):sha256(f.read_bytes()).hexdigest() for f in sorted(base.rglob("*.gz"))})


def multidesign(v,arm):
    return np.column_stack((np.ones(len(v["p"])),~v["dry"],v["design"][arm]))


def multifit(panels,arm):
    x=np.vstack([multidesign(v,arm) for v in panels]);p=np.concatenate([v["p"] for v in panels]);y=np.concatenate([v["rows"][:,-1] for v in panels])
    w=np.concatenate([np.full(len(v["p"]),1/(len(panels)*len(v["p"]))) for v in panels])
    z=logit(p)
    def objective(b):
        s=z+x@b;q=expit(s)
        return w@(np.logaddexp(0,s)-y*s)+.0001*(b@b),x.T@(w*(q-y))+.0002*b
    opt=minimize(objective,np.zeros(x.shape[1]),method="L-BFGS-B",jac=True,bounds=[(-2,2)]*2+[(0,3)]*(x.shape[1]-2),options={"ftol":1e-14,"gtol":1e-10})
    if not opt.success:raise ValueError(opt.message)
    return opt.x.tolist()


def multi_prediction(v,arm,b):
    return expit(logit(v["p"])+multidesign(v,arm)@b)


def fresh():
    years=("2023","2024","2025")
    development={k:panel(k) for k in years}
    validation={}
    for k in ARMS:
        val={}
        for exclude,v in development.items():
            coef=multifit([x for year,x in development.items() if year!=exclude],k)
            q=multi_prediction(v,k,coef);val[exclude]=float(np.mean((v["rows"][:,-1]-q)**2))
        validation[k]=dict(per_year=val,brier=float(np.mean(list(val.values()))))
    winner=min(ARMS,key=lambda k:validation[k]["brier"])
    all_parts=list(development.values());b=multifit(all_parts,winner);null=multifit(all_parts,"unchanged")
    lock=dict(arm=winner,coef=b,coast_only_coefficients=null,training_years=years,held_year="2022",cv=validation)
    lockfile=CACHE/"multiyear-lock.json";text=json.dumps(lock,indent=2)+"\n"
    if lockfile.exists() and lockfile.read_text()!=text:raise ValueError("Multiwinter lock changed")
    lockfile.write_text(text)
    completeness=acquire_sparse_coast("2022")
    v=panel("2022")
    q=multi_prediction(v,winner,b);p=multi_prediction(v,"unchanged",null)
    results={}
    for name,mask in (("all",np.ones(len(q),bool)),("dry",v["dry"]),("inland_rain_dry_coast",v["dry"]&v["wet30"]),("wet_hour",~v["dry"])):
        if not mask.any():
            results[name]=None;continue
        m=compare([(v["rows"][mask],q[mask],p[mask],v["p"][mask])])
        m["vs_coast_refit"]=m.pop("vs_old");m["vs_coastal_backup"]=m.pop("vs_constant")
        m["scores"]=dict(station=m["scores"]["elapsed"],coast_refit=m["scores"]["previous"],coastal_backup=m["scores"]["constant"])
        results[name]=m
    one=assess(v,json.loads((CACHE/"augmented-lock.json").read_text())["best_station_arm"])
    results["single_year_forced"]={k:metrics([t]) for k,t in one.items()}
    results["coverage"]=completeness|dict(neighbor_available=int(v["valid"].sum()),neighbor_digest=v["sha256"])
    dest=HERE/"neighbor-scores.json";s=json.loads(dest.read_text());s["fresh_2022"]=results;dest.write_text(json.dumps(s,indent=2,allow_nan=False)+"\n")


def supplemental():
    model=json.loads((CACHE/"multiyear-lock.json").read_text())
    additional_coverage={y:acquire_sparse_coast(y) for y in ("2022fall","2023fall","2026fall")}
    result={}
    pooled={}
    for year in ("2022fall","2023fall","2026fall","2022","2026"):
        v=panel(year);q=multi_prediction(v,model["arm"],model["coef"])
        p=multi_prediction(v,"unchanged",model["coast_only_coefficients"])
        pooled[year]=(v["rows"],q,p,v["p"])
        gated=v["design"][model["arm"]].ravel()>0
        no_inland_same_coef=expit(logit(v["p"])+model["coef"][0]+(~v["dry"])*model["coef"][1])
        y=v["rows"][:,-1]
        regions={"whole":np.ones(len(q),bool),"dry":v["dry"],"trigger":gated}
        result[year]={}
        for key,s in regions.items():
            if not s.any():
                result[year][key]=dict(n=0,wet=0)
                continue
            m=compare([(v["rows"][s],q[s],p[s],v["p"][s])])
            refit=compare([(v["rows"][s],p[s],v["p"][s],v["memory"][s])])
            residual=compare([(v["rows"][s],q[s],no_inland_same_coef[s],v["p"][s])])
            result[year][key]=dict(n=m["n"],wet=m["wet"],wet_dates=m["wet_dates"],trigger_count=int(gated[s].sum()),
                scores=m["scores"],station_vs_matched_refit=m["vs_old"],station_vs_original=m["vs_constant"],
                refit_vs_original=refit["vs_old"],station_effect_fixed_calibration=residual["vs_old"])
        for name,loss in (("best",-1),("worst",1)):
            idx=np.flatnonzero(gated)
            if not len(idx):continue
            i=idx[np.argmax(loss*((q[idx]-y[idx])**2-(p[idx]-y[idx])**2))]
            t=origin(year)+int(v["local"][i])*MINUTE
            result[year][name]=dict(target=t.isoformat(),cutoff=(t-50*MINUTE).isoformat(),wet=int(y[i]),
                                    rain30_mm=float(v["rain"][i]),station=float(q[i]),coast=float(p[i]))
    for year,coverage in additional_coverage.items():result[year]["coverage"]=coverage
    paired=[pooled[y] for y in ("2022fall","2022")]
    m=compare(paired)
    n=compare([(rows,p,old,old) for rows,_,p,old in paired])
    result["pooled_2022_winter_autumn"]=dict(n=m["n"],wet=m["wet"],wet_dates=m["wet_dates"],scores=m["scores"],
        station_vs_matched_refit=m["vs_old"],station_vs_original=m["vs_constant"],refit_vs_original=n["vs_old"])
    dest=HERE/"neighbor-scores.json";out=json.loads(dest.read_text());out["multiyear_transfer"]=result
    dest.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    run()
    augmented()
    fresh()
    supplemental()
