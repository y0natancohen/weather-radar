"""Audit February reuse, wet support and cached radar on the original point-time calendar."""
from collections import Counter
import csv
from datetime import datetime,timedelta
import gzip
import json
import os
from pathlib import Path
import statistics
import sys

HERE=Path(__file__).resolve().parent
R=HERE.parent
sys.path[:0]=[str(R/"07-point"),str(R)]
from models import image_fields,UnsupportedFrame
from observations import load_minutes
from panels import TZ,LEADS

MIN=timedelta(minutes=1)
BEGIN=datetime(2026,2,1,tzinfo=TZ)
END=datetime(2026,3,1,tzinfo=TZ)
stamp=lambda t:t.strftime("%Y%m%d%H%M")


def cache_inventory(wanted):
    candidates={}
    records={}
    for folder,dirs,files in os.walk(R.parent):
        path=Path(folder)
        if path==HERE/"work/feb-cache":
            dirs.clear()
            continue
        for name in files:
            if name.endswith(".png") and name[:-4] in wanted:
                file=path/name
                if file.is_file():
                    candidates.setdefault(name[:-4],set()).add(file.resolve())
            elif name=="transfers.jsonl":
                for line in (path/name).read_text().splitlines():
                    event=json.loads(line)
                    if isinstance(event,list):
                        k,v=event
                    elif "frame" in event:
                        k,v=event["frame"],event["result"]
                    else:
                        continue
                    if k in wanted:
                        records.setdefault(k,set()).add(v["status"])
    state={}
    verified={}
    sizes=[]
    for k in wanted:
        state[k]="previously_unavailable" if records.get(k,set())&{"404","unsupported"} else "unresolved"
        for p in sorted(candidates.get(k,set())):
            try:
                image_fields(p)
            except UnsupportedFrame:
                state[k]="previously_unavailable"
                continue
            state[k]="available"
            verified[k]=p
            sizes.append(p.stat().st_size)
            break
    return state,sizes,verified


def rows(path):
    with gzip.open(path,"rt") as stream:
        yield from csv.DictReader(stream)


def main():
    obs=load_minutes(cache=R/"07-point/cache/gauge")
    inscope={t.astimezone(TZ):v for t,v in obs.items() if BEGIN<=t<END}
    wet=sorted(t for t,v in inscope.items() if v>0)
    wet_grid=[stamp(t) for t in wet if t.minute%5==0]
    episodes=[]
    for t in wet:
        if not episodes or t-episodes[-1][-1]>timedelta(hours=6):
            episodes.append([])
        episodes[-1].append(t)
    planned={}
    t=BEGIN+15*MIN
    while t+max(LEADS)*MIN<END:
        if all(t+k*MIN in inscope for k in LEADS):
            planned[stamp(t)]=(t+25*MIN,tuple(stamp(t-j*MIN) for j in (15,10,5,0)))
        t+=5*MIN
    panel=R/"07-point"
    design=json.loads((panel/"february-design.json").read_text())
    if len(planned)!=design["counts"]["eligible"]:
        raise ValueError("Clock differs from previous February study")
    scored={r["scan"]:int(r["y"]) for r in rows(panel/"predictions.csv.gz") if r["split"]=="february" and r["age"]=="10" and r["horizon"]=="15" and r["model"]=="finalist"}
    if any(y!=int(inscope[planned[k][0]]>0) for k,y in scored.items()):
        raise ValueError("Prior label mismatch")
    overlap={phase:sum(1 for r in rows(R/phase/"predictions.csv.gz") if r["supported"]=="1" and r["scan"] in planned) for phase in ("15-census","16-forward")}
    train={k:len(set(planned)&set(json.loads((panel/f"{k}-supported.json").read_text()))) for k in ("train","train_old","selection")}
    needed={frame for target,frames in planned.values() for frame in frames}
    status,sizes,_=cache_inventory(needed)
    def state(frames):
        if all(status[f]=="available" for f in frames):return "available"
        if any(status[f]=="previously_unavailable" for f in frames):return "previously_unavailable"
        return "unresolved"
    groups={k:Counter() for k in ("all","wet","prior_scored","additional","additional_wet")}
    for k,(t,frames) in planned.items():
        s=state(frames)
        groups["all"][s]+=1
        if inscope[t]>0:groups["wet"][s]+=1
        groups["prior_scored" if k in scored else "additional"][s]+=1
        if k not in scored and inscope[t]>0:groups["additional_wet"][s]+=1
    stats=Counter(status.values())
    out=dict(period="2026-02-01 through 2026-02-28 Asia/Jerusalem",known_minutes=len(inscope),all_wet_minutes=len(wet),all_wet_five_minute_timestamps=wet_grid,
             episodes_six_hour_gap=[dict(first=stamp(e[0]),last=stamp(e[-1]),wet_minutes=len(e),wet_grid=sum(t.minute%5==0 for t in e)) for e in episodes],
             clock="Replicate phase07 eligibility over all leads: scan plus 10m issue age, +15 target; 15m earlier radar and all original target horizons inside February.",
             eligible=len(planned),sampled=len(design["weights"]),previous_exact15_scored=len(scored),previous_scored_wet=sum(scored.values()),
             prior_dense_supported_scans=overlap,prior_development_selection_supported_scans=train,frame_counts=stats,clock_counts=groups,
             bytes_per_local_frame_median=statistics.median(sizes),estimated_unresolved_bytes_at_local_median=stats["unresolved"]*statistics.median(sizes))
    (HERE/"census-plan.json").write_text(json.dumps(out,indent=2)+"\n")
    print(stats,groups,len(wet),len(wet_grid),len(episodes),len(planned),len(scored))
if __name__=="__main__":
    main()
