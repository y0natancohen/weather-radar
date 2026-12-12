"""Verify locked gauge forecasts with predeclared stratified inclusion weights."""
from datetime import datetime,timedelta,timezone
from concurrent.futures import ProcessPoolExecutor
from zoneinfo import ZoneInfo
from collections import Counter
import hashlib,json,sys
from pathlib import Path
import numpy as np
from gauge15 import minute_rows,cases,probs
from study_surface import HERE,BANK,RESEARCH,DATE,as_winter,dump
from acquire import CACHE
import round2_collect as archive

BASE=CACHE/"enriched"
LOCK=HERE/"gauge15-lock.json"
BLOCKS=("2025-10-27","2026-03-16")
TZ=ZoneInfo("Asia/Jerusalem")
def label(t):return t.astimezone(TZ).strftime(DATE)
def clock(t):return t.astimezone(timezone(timedelta(hours=2))).strftime(DATE)
def design():
    origins={}; totals={};by_day={}
    for block in BLOCKS:
        local=datetime.fromisoformat(block).replace(tzinfo=TZ)
        start=local.astimezone(timezone.utc);end=(local+timedelta(days=28)).astimezone(timezone.utc)
        t=start+timedelta(minutes=15)
        data=minute_rows(clock(start),clock(end))
        totals[block]=Counter()
        while t+timedelta(minutes=15)<end:
            stamp=label(t);minute=[clock(t+timedelta(minutes=j)) for j in range(11,16)]
            dates=by_day.setdefault(stamp[:8],Counter())
            if any(k not in data for k in minute):
                dates["missing"]+=1;totals[block]["missing"]+=1
            else:
                level=sum(float(data[k]) for k in minute)
                if level<0:raise ValueError("Negative gauge")
                wet=level>0;tag="wet" if wet else "dry"
                dates[tag]+=1;totals[block][tag]+=1
                h=hashlib.sha256(("TA-gauge-panel-v1/"+stamp).encode()).digest()
                if wet or int.from_bytes(h,"big")*30 < 2**256:
                    origins[stamp]={"gauge_mm":level,"block":block,
                                    "inputs":[label(t+timedelta(minutes=d)) for d in (-15,-10,-5,0)]}
                    totals[block]["sample_"+tag]+=1
            t+=timedelta(minutes=5)
    dump("enriched-design.json",dict(origins=origins,population=totals,by_day=by_day,
         lock_sha=hashlib.sha256(LOCK.read_bytes()).hexdigest()))
    print(totals,"requests upper bound",len({k for a in origins.values() for k in a['inputs']}),flush=True)

def collect():
    BASE.mkdir(exist_ok=True)
    d=json.loads((HERE/"enriched-design.json").read_text());keys=sorted({k for r in d['origins'].values() for k in r["inputs"]})
    archive.ROOT=BASE
    root=HERE.parent/"confirm"
    prior={}
    for p in (root/"manifest.json",root/"supplement.json"):
        prior.update(json.loads(p.read_text())["frames"])
    log=BASE/"transfers.jsonl"
    rows=dict(json.loads(s) for s in log.read_text().splitlines()) if log.exists() else {}
    for k in set(keys)&set(prior):
        r=prior[k]
        if r["status"]=="ok":
            src=root/"cache"/(k+".png")
            if hashlib.sha256(src.read_bytes()).hexdigest()!=r['sha256']:raise ValueError(k)
            dest=BASE/(k+".png")
            if not dest.exists():dest.symlink_to(src)
        rows[k]=r
    with log.open('a',buffering=1) as f:
        for attempt in range(3):
            pending=[k for k in keys if k not in rows or rows[k]["status"] not in ("ok","unsupported","404")]
            print("remaining",attempt,len(pending),flush=True)
            for i in range(0,len(pending),100):
                for k,r in archive.transfer(pending[i:i+100]):
                    rows[k]=r;print(json.dumps([k,r]),file=f)
    usable=[s for s,r in d["origins"].items() if all(rows[k]["status"]=="ok" for k in r["inputs"])]
    dump("enriched-manifest.json",dict(usable=usable,frames=rows,source=archive.BASE))
    print("complete",len(usable),"of",len(d['origins']),flush=True)

def compute(job):
    stamp,keys=job
    sys.path.insert(0,str(RESEARCH/"05-sequence"))
    from features import features,image_fields
    z=features([image_fields(BASE/(k+".png")) for k in keys],(2,3))
    out=BASE/"targets"/(stamp+".npz")
    np.savez_compressed(out,minutes=[10,15],combined=z["combined"])
    return stamp

def weighted(y,p,c,w):
    pred=p>=c
    hit=w[pred&y].sum();fa=w[pred&~y].sum();miss=w[~pred&y].sum()
    dry=w[~pred&~y].sum()
    return dict(hits=float(hit),false_alerts=float(fa),misses=float(miss),correct_dry=float(dry),
                brier=float(np.average((p-y)**2,weights=w)),csi=float(hit/(hit+fa+miss)) if hit+fa+miss else None)
def score():
    d=json.loads((HERE/"enriched-design.json").read_text())
    if hashlib.sha256(LOCK.read_bytes()).hexdigest()!=d['lock_sha']:raise ValueError("lock")
    manifest=json.loads((HERE/"enriched-manifest.json").read_text())
    keys=manifest["usable"]
    dest=BASE/"targets";dest.mkdir(exist_ok=True)
    pending=[(s,d["origins"][s]["inputs"]) for s in keys if not (dest/(s+".npz")).exists()]
    with ProcessPoolExecutor(4) as pool:list(pool.map(compute,pending,chunksize=5))
    X,y,ts=cases(keys,dest)
    if list(ts)!=list(keys) or any(bool(d["origins"][s]["gauge_mm"])!=wet for s,wet in zip(ts,y)):raise ValueError("gauge mismatch")
    lock=json.loads(LOCK.read_text());models=lock["models"]
    group=np.array([(datetime.strptime(s,DATE)-datetime.fromisoformat(d['origins'][s]['block'])).days//2 + (14 if d['origins'][s]['block']==BLOCKS[1] else 0) for s in ts])
    w=np.where(y,1,30)
    specs=["fixed_point_035",lock["probability"],lock["categorical"]];base=probs(models[specs[0]],X)
    results={};audit={}
    for k in specs:
        p=probs(models[k],X);c=models[k]["threshold"]
        agg=weighted(y,p,c,w)
        rng=np.random.default_rng(42);br=[];cs=[]
        for i in range(2000):
            wt=w*np.bincount(rng.integers(0,28,28),minlength=28)[group]
            if not wt.sum():continue
            m=weighted(y,p,c,wt);b=weighted(y,base,.35,wt);br.append(b["brier"]-m["brier"])
            if m["csi"] is not None and b["csi"] is not None:cs.append(m["csi"]-b["csi"])
        results[k]=dict(weighted=agg,raw=weighted(y,p,c,np.ones(len(y))),paired_brier_gain=np.quantile(br,[.025,.975]).tolist(),paired_csi_gain=np.quantile(cs,[.025,.975]).tolist(),finite_csi_draws=len(cs))
        changed=np.flatnonzero((p>=c)!=(base>=.35))
        audit[k]=[dict(stamp=ts[i],wet=bool(y[i]),new_wet=bool(p[i]>=c),gauge_mm=d["origins"][ts[i]]["gauge_mm"],base=float(base[i]),score=float(p[i])) for i in changed]
    # All confirmed wet bins were sampled, so event-start recall needs no dry-bin weighting.
    storms=[]
    for stamp,r in sorted(d["origins"].items()):
        if not r['gauge_mm']:continue
        actual=datetime.strptime(stamp,DATE).replace(tzinfo=TZ).astimezone(timezone.utc)
        if not storms or actual-storms[-1][-1][1]>timedelta(minutes=30):
            storms.append([])
        storms[-1].append((stamp,actual))
    row={s:i for i,s in enumerate(ts)}
    event_summary={}
    for k in specs:
        wet_pred=probs(models[k],X)>=models[k]["threshold"]
        first_valid=[row[event[0][0]] for event in storms if event[0][0] in row]
        observed=[[row[s] for s,_ in event if s in row] for event in storms]
        event_summary[k]=dict(total_episodes=len(storms),first_bin_supported=len(first_valid),
                              forecast_wet_on_first_bin=int(np.sum(wet_pred[first_valid])),
                              any_supported=sum(bool(event) for event in observed),
                              any_hit=sum(any(wet_pred[i] for i in event) for event in observed))
    strata={block:Counter("wet" if d['origins'][s]['gauge_mm'] else "dry" for s in keys if d["origins"][s]["block"]==block) for block in BLOCKS}
    dump("enriched-results.json",dict(population=d["population"],included_supported=strata,arms=results,all_changed_alerts=audit,episode_recall=event_summary))
    print(strata,{k:(r["raw"],r["weighted"],r["paired_csi_gain"]) for k,r in results.items()},flush=True)
if __name__=="__main__":{"design":design,"collect":collect,"score":score}[sys.argv[1]]()
