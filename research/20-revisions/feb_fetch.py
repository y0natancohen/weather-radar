"""Complete February radar acquisition and replay every supported issue on its frozen schedule."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
import fcntl
import gzip
import json
from pathlib import Path
import numpy as np

import census_score as local
from census_plan import BEGIN,END,LEADS,MIN,cache_inventory,stamp
import round2_collect as archive
from tournament import predict

HERE=local.HERE
CACHE=HERE/"work/feb-cache"
R=local.R


def schedule(obs):
    keys={}
    t=BEGIN+15*MIN
    while t+max(LEADS)*MIN<END:
        if all(t+k*MIN in obs for k in LEADS):
            keys[stamp(t)]=tuple(stamp(t-j*MIN) for j in (15,10,5,0))
        t+=5*MIN
    if len(keys)!=8047:raise ValueError("February clock changed")
    return keys


def acquire(required):
    seed=CACHE/"seed.json"
    if not seed.exists():
        states,_,paths=cache_inventory(required)
        seed.write_text(json.dumps(dict(state=states,paths={k:str(p) for k,p in paths.items()})))
    data=json.loads(seed.read_text())
    states=data["state"]
    paths={k:Path(p) for k,p in data["paths"].items()}
    needed=sorted(k for k,v in states.items() if v=="unresolved")
    if len(needed)!=3028:raise ValueError("Unresolved membership differs from baseline inventory")
    log=CACHE/"receipts.jsonl"
    records={}
    if log.exists():
        for k,v in map(json.loads,log.read_text().splitlines()):
            if v["status"] in ("403","429"):raise RuntimeError("Archive signaled access limit")
            records[k]=v
    archive.ROOT=CACHE
    with log.open("a",buffering=1) as f:
        for _ in range(4):
            pending=[k for k in needed if k not in records or records[k]["status"] not in ("ok","404","unsupported")]
            if not pending:break
            for i in range(0,len(pending),96):
                for key,result in archive.transfer(pending[i:i+96]):
                    records[key]=result
                    f.write(json.dumps([key,result])+"\n")
                print(len(records),len(needed),flush=True)
    for k in needed:
        result=records[k]
        if result["status"]=="ok":
            path=CACHE/(k+".png")
            if local.forecast.digest(path)!=result["sha256"]:raise ValueError("Corrupt frame "+k)
            paths[k]=path
        elif result["status"] not in ("404","unsupported"):
            raise RuntimeError("Unresolved transfer "+k)
    return paths,Counter(v["status"] for v in records.values())


def main():
    CACHE.mkdir(parents=True,exist_ok=True)
    with (CACHE/"acquire.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        obs=local.mixture.G.load_minutes(R/"07-point/cache/gauge")
        frames=schedule(obs)
        paths,counts=acquire(set().union(*frames.values()))
        score(obs,frames,paths,counts)


def project_six(paths):
    return local.forecast.winter.point(paths)


def score(obs,frames,paths,counts):
    for p,h in local.forecast.LOCKS.items():
        if local.forecast.digest(p)!=h:raise ValueError("Changed model lock")
    available=[k for k,seq in frames.items() if all(s in paths for s in seq)]
    jobs=[tuple(paths[s] for s in frames[k]) for k in available]
    with ProcessPoolExecutor(4,initializer=local.forecast.single_thread) as pool:
        fields=dict(zip(available,pool.map(project_six,jobs,chunksize=32),strict=True))
    records=[]
    for k in frames:
        target=local.mixture.G.issue_time(k)+15*MIN
        live,growth,lag5=fields[k][3:] if k in fields else (0.,0.,0.)
        records.append(dict(scan=k,horizon=15,w=1,y=int(obs[target]>0),live=live,growth=growth,lag5=lag5))
    config=json.loads((R/"14-dense/lock.json").read_text())
    p,live,q,_,_=local.mixture.prediction_inputs(records,obs,config)
    mask=np.array([r["scan"] in fields for r in records])
    climate=json.loads((R/"07-point/lock.json").read_text())["climatology"]
    fallback=float(predict([dict(age=10,horizon=15,features={})],climate)[0])
    arms={"growth":p,"live":live,"challenger":q}
    orig=local.rows(R/"07-point/predictions.csv.gz")
    old={r["scan"]:float(r["p"]) for r in orig if r["age"]=="10" and r["horizon"]=="15" and r["split"]=="february" and r["model"]=="finalist"}
    for i,row in enumerate(records):
        if row["scan"] in old:
            np.testing.assert_allclose(p[i],old[row["scan"]],rtol=1e-5,atol=2e-7)
    out=dict(clock=len(records),usable=len(fields),wet=int(sum(r["y"] for r in records)),downloaded_status=counts,fallback_probability=fallback)
    for key,use in (("paired",mask),("fallback",np.ones(len(mask),bool))):
        subset=[r for r,keep in zip(records,use) if keep]
        pred={model:np.where(mask,v,fallback)[use] for model,v in arms.items()}
        out[key]=local.mixture.G.evaluate(subset,pred,mask[use],obs)
    new=np.array([r["scan"] not in old for r in records])&mask
    out["other_supported"]={"n":int(new.sum()),"wet":sum(r["y"] for r,b in zip(records,new) if b),"brier":{k:float(np.mean((v[new]-np.array([r["y"] for r,b in zip(records,new) if b]))**2)) for k,v in arms.items()}}
    with gzip.open(CACHE/"predictions.csv.gz","wt",newline="") as s:
        writer=csv.writer(s);writer.writerow(["scan","target","wet","supported","growth","live","challenger","live15","growth15","lag15","live5","lag5","growth5"])
        for i,r in enumerate(records):
            writer.writerow([r["scan"],(local.mixture.G.issue_time(r["scan"])+15*MIN).isoformat(),r["y"],int(mask[i]),*[float(v[i]) if mask[i] else "" for v in arms.values()],*[r[k] if mask[i] else "" for k in ("live","growth","lag5")],*(fields[r["scan"]][:3] if mask[i] else ("","",""))])
    dest=HERE/"february.json"
    tmp=CACHE/"summary.tmp"
    tmp.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    tmp.replace(dest)
    print("Complete",out["usable"],out["paired"]["gain_vs_growth"],flush=True)

if __name__=="__main__":
    main()
