"""Re-estimate the two frozen radar probabilities on the preregistered spring calendar."""
from collections import Counter,defaultdict
import csv
from datetime import datetime,timezone,timedelta
import fcntl
import gzip
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

import numpy as np

HERE=Path(__file__).resolve().parent
R=HERE.parents[1]
sys.path.insert(0,str(R/"15-census"))
import forecast as winter
import round2_collect as radar
from observations import WINTER,load_minutes
g=winter.trial.gauge

LOCAL=ZoneInfo("Asia/Jerusalem")
START=datetime(2026,3,16,tzinfo=LOCAL).astimezone(timezone.utc)
END=datetime(2026,4,13,tzinfo=LOCAL).astimezone(timezone.utc)
MIN=timedelta(minutes=1)

def gauge():
    cache=R/"06-fusion/surface/cache"
    folder=HERE/"cache/gauge";folder.mkdir(exist_ok=True,parents=True)
    hashes={}
    for f in ("minute-202603150000-202603290000.json.gz","minute-202603290000-202604120000.json.gz","minute-202604120000-202604130000.json.gz"):
        src=cache/f;dest=folder/f
        if not dest.exists():dest.symlink_to(src.resolve())
        hashes[f]=sha256(src.read_bytes()).hexdigest()
    obs=load_minutes(cache=folder)
    p=cache/"202603150000-202604130000.json";hashes[p.name]=sha256(p.read_bytes()).hexdigest()
    totals={}
    for r in json.loads(p.read_bytes())["data"]["records"]:
        if r["sid"]!="178":continue
        end=datetime.strptime(r["date_for_sort"],"%Y%m%d%H%M").replace(tzinfo=WINTER)
        if r["Rain"] is None or r["Rain"]=="-":continue
        v=float(r["Rain"])
        if not np.isfinite(v) or v<0 or end in totals and totals[end]!=v:raise ValueError("Invalid interval")
        totals[end]=v
    receipts=Counter()
    for i in range(0,int((END-START)/MIN)+10,10):
        end=START+i*MIN
        if end not in totals:
            receipts["missing_interval"]+=1;continue
        times=[end-j*MIN for j in range(10)]
        seen=[obs[t] for t in times if t in obs]
        if not math.isclose(sum(seen),totals[end],abs_tol=1e-6):
            receipts["conflicting_intervals"]+=1
            for t in times:obs.pop(t,None)
            continue
        receipts["matched_intervals"]+=1
        for t in times:
            if t not in obs:
                receipts["imputed_zero"]+=1;obs[t]=0.
    return obs,dict(hashes=hashes,reconciliation=dict(receipts))

def sample(obs):
    clock=[];days=defaultdict(list)
    issue=START+25*MIN
    while issue+15*MIN<END:
        target=issue+15*MIN
        when=lambda i:(issue-i*MIN).astimezone(LOCAL).strftime("%Y%m%d%H%M")
        frames=[when(i) for i in (25,20,15,10)]
        mm=obs.get(target);day=target.astimezone(LOCAL).date().isoformat()
        r=dict(issue=issue.isoformat(),target=target.isoformat(),scan=frames[-1],frames=frames,day=day,
               y=None if mm is None else int(mm>0))
        clock.append(r)
        if mm is not None:days[day].append(r)
        issue+=5*MIN
    selected=[]
    for group in days.values():
        wet=[r for r in group if r["y"]];dry=[r for r in group if not r["y"]]
        for r in wet:r["w"]=1
        n=math.ceil(len(dry)/30)
        ranked=sorted(dry,key=lambda r:sha256(("spring-march-2026-v1/"+r["issue"]).encode()).digest())[:n]
        for r in ranked:r["w"]=len(dry)/n
        selected+=wet+ranked
    return clock,sorted(selected,key=lambda r:r["issue"])

def capture(keys):
    dest=HERE/"cache/radar";dest.mkdir(parents=True,exist_ok=True);radar.ROOT=dest
    status={}
    log=HERE/"cache/transfers.jsonl"
    if log.exists():
        for k,v in map(json.loads,log.read_text().splitlines()):status[k]=v
        if any(v["status"] in ("429","403") for v in status.values()):raise RuntimeError("IMS access limit")
    for folder,dirs,files in os.walk(R):
        if Path(folder)==HERE:
            dirs.clear();continue
        for f in files:
            if f.endswith(".png") and f[:-4] in keys:
                k=f[:-4];src=Path(folder)/f;path=dest/f
                if not path.exists() and src.is_file():path.symlink_to(src.resolve())
    cache=sum((dest/(k+".png")).exists() for k in keys)
    print("Frames:",len(keys),"already local:",cache,flush=True)
    with log.open("a",buffering=1) as out:
        for _ in range(3):
            pending=[k for k in sorted(keys) if k not in status or status[k]["status"] not in ("ok","404","unsupported")]
            if not pending:break
            for i in range(0,len(pending),96):
                for k,v in radar.transfer(pending[i:i+96]):
                    status[k]=v;out.write(json.dumps([k,v])+"\n")
                print("Round progress",i+len(pending[i:i+96]),"/",len(pending),flush=True)
    for k,v in status.items():
        if v["status"]=="ok" and sha256((dest/(k+".png")).read_bytes()).hexdigest()!=v["sha256"]:raise ValueError("Invalid frame digest")
    return status


def score(rows):
    if not rows:return dict(n=0)
    y=np.asarray([r["y"] for r in rows]);w=np.array([r["w"] for r in rows])
    days=np.array([(datetime.fromisoformat(r["day"]).date()-START.astimezone(LOCAL).date()).days for r in rows])
    probs={k:np.array([r[k] for r in rows]) for k in ("growth","live")}
    loss={k:(p-y)**2 for k,p in probs.items()}
    parts=np.column_stack([np.bincount(days//2,weights=v,minlength=14) for v in (w,w*loss["growth"],w*loss["live"])])
    rng=np.random.default_rng(2903);draw=parts[rng.integers(14,size=(5000,14))].sum(axis=1);draw=draw[draw[:,0]>0]
    scor={}
    for k,p in probs.items():
        scor[k]=dict(brier=float(np.average(loss[k],weights=w)),nll=float(np.average(-np.log(np.where(y,p,1-p)),weights=w)),
                     mean_probability=float(np.average(p,weights=w)),wet_contribution=float(np.average(y*loss[k],weights=w)),dry_contribution=float(np.average((1-y)*loss[k],weights=w)))
    return dict(n=len(y),wet=int(y.sum()),wet_dates=len(set(days[y==1])),observed=float(np.average(y,weights=w)),scores=scor,
                skill=1-scor["growth"]["brier"]/scor["live"]["brier"],gain_ci=np.quantile((draw[:,2]-draw[:,1])/draw[:,0],[.025,.975]).tolist(),
                skill_ci=np.quantile(1-draw[:,1]/draw[:,2],[.025,.975]).tolist())

def main():
    reg=json.loads((HERE/"protocol.json").read_text())
    if sha256((R/"07-point/lock.json").read_bytes()).hexdigest()!=reg["model_sha256"]:raise ValueError("Frozen model changed")
    obs,truth=gauge();clock,chosen=sample(obs)
    older={};old_fields={}
    for p in (R/"08-point/panel.csv.gz",R/"08-point/cache/half-hour-panel.csv.gz"):
        with gzip.open(p,"rt") as f:
            for r in csv.DictReader(f):
                if r["horizon"]=="15" and r["split"]=="spring":
                    t=datetime.fromisoformat(r["target_utc"])
                    if t in obs and (obs[t]>0)!=bool(int(r["y"])):raise ValueError("Previously known label mismatch")
                    older[t]=int(r["y"])
                    old_fields[t]=(float(r["growth"]),float(r["live"]))
    origin_key=lambda r:datetime.fromisoformat(r["target"])
    truth.update(planned=len(clock),known=sum(r["y"] is not None for r in clock),wet=sum(r["y"]==1 for r in clock),
            wet_dates=len({r["day"] for r in clock if r["y"]==1}),selected=len(chosen),prior_supported=len(older),prior_wet=sum(older.values()))
    (HERE/"gauge.json").write_text(json.dumps(truth,indent=2)+"\n")
    print("Gauge:",truth,flush=True)
    states=capture({k for r in chosen for k in r["frames"]})
    usable=[];overlap_delta=[]
    for r in chosen:
        statuses=[states[k]["status"] for k in r["frames"]]
        r["status"]="ok" if statuses==["ok"]*4 else ",".join(sorted(set(s for s in statuses if s!="ok")))
        if r["status"]!="ok":continue
        points=winter.point(tuple(radar.ROOT/(k+".png") for k in r["frames"]))
        if origin_key(r) in old_fields:
            delta=float(np.max(np.abs(np.array([points[4],points[3]])-old_fields[origin_key(r)])))
            overlap_delta.append(delta)
            if delta>3e-6:raise ValueError(f"Spring radar projection changed on overlapping origin: {delta}")
        inputs=[dict(horizon=15,growth=points[4],live=points[3])]
        r.update(growth=float(g.base(inputs,"finalist")[0]),live=float(g.base(inputs,"reference")[0]))
        usable.append(r)
    prior_dates={k.astimezone(LOCAL).date().isoformat() for k,y in older.items() if y}
    unseen=[r for r in usable if origin_key(r) not in older]
    new_dates=[r for r in usable if r["day"] not in prior_dates]
    out=dict(gauge=truth,overlap_field_max_difference=max(overlap_delta,default=None),frame_status=Counter(v["status"] for v in states.values()),sample_status=Counter(r["status"] for r in chosen),
             all=score(usable),previously_unscored_origins=score(unseen),outside_previous_wet_dates=score(new_dates),
             usable_wet_dates=sorted({r["day"] for r in usable if r["y"]}),previous_wet_dates=sorted(prior_dates),cases=chosen)
    (HERE/"scores.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    print(out["all"],out["previously_unscored_origins"],flush=True)
if __name__=="__main__":
    with (HERE/"study.lock").open("a") as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        main()
