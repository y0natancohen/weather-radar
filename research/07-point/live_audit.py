"""Retrospective gauge forecast replay from the recorded live scan and actual log time."""
import csv
import gzip
import hashlib
import json
import math
import re
import subprocess
import sys
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
from scipy.special import expit

from observations import load_minutes
from predictors import HERE, X, Y, features, input_stamps, radar_image
import round2_collect as archive

CACHE=HERE/"cache/live"
LOCAL=ZoneInfo("Asia/Jerusalem")
UTC=timezone.utc
MIN=timedelta(minutes=1)
LOG_END="2026-12-07 21:20"
SCAN=re.compile(r"IMS scan (2026-12-07 \d{2}:\d{2}) IST")


def events():
    path=CACHE/"attempts.json"
    if not path.exists():
        rows=[]
        for line in (HERE.parents[1]/"rain.log").read_text().splitlines():
            if not "2026-12-07 00:00"<=line[:16]<=LOG_END:
                continue
            match=SCAN.search(line)
            status=("unknown scan" if not match else "stale" if "stale or future scan" in line else
                    "unknown observation" if "home=unknown" in line else "forecast unavailable" if "forecast unavailable" in line else
                    "binary forecast logged" if "primary=" in line else "observation logged")
            rows.append(dict(issued=line[:19],scan=match.group(1) if match else None,status=status))
        path.write_text(json.dumps(rows,indent=1))
    return json.loads(path.read_text())


def collect_frames(rows):
    archive.ROOT=CACHE/"frames"
    archive.ROOT.mkdir(exist_ok=True)
    dest=CACHE/"frames.json"
    memo=json.loads(dest.read_text()) if dest.exists() else {}
    names={name for r in rows if r["status"] in ("binary forecast logged","observation logged","forecast unavailable")
           for name in input_stamps(datetime.fromisoformat(r["scan"]).strftime("%Y%m%d%H%M"))}
    for attempt in range(3):
        todo=sorted(k for k in names if k not in memo or memo[k]["status"] not in ("ok","404","unsupported"))
        if not todo: break
        memo.update(archive.transfer(todo))
        dest.write_text(json.dumps(memo,indent=1))
    return memo


def fetch_gauge():
    stamp=datetime.now(UTC)
    start,end="202612071100","202612072136"
    url=f"https://ims.gov.il/en/envista_station_data_time_range/299/Rain_1_min/{start}/{end}/1/W/C/M/W"
    raw=subprocess.check_output(["curl","-fsSL","--max-time","45","--retry","2",url])
    records=json.loads(raw)["data"]["records"]
    if not records or any(r["sid"]!="299" for r in records):
        raise ValueError("Unexpected coastal gauge response")
    folder=CACHE/"gauge"
    folder.mkdir(exist_ok=True)
    (folder/f"minute-{start}-{end}.json.gz").write_bytes(gzip.compress(raw))
    (folder/"retrieved.json").write_text(json.dumps(stamp.isoformat()))
    return load_minutes(cache=folder)


def read_probabilities(scan, issue, target, models):
    delta=(target-scan).total_seconds()/60
    if not delta.is_integer() or not 15<=delta<=31:
        raise ValueError(f"Unexpected lead {delta}")
    age=(issue-scan).total_seconds()/60
    inputs=[radar_image(CACHE/"frames"/(s+".png")) for s in input_stamps(scan.strftime("%Y%m%d%H%M"))]
    if any(frame is None for frame in inputs):
        raise ValueError(f"Radar validation changed at {scan}")
    lo,hi=math.floor(delta/5),math.ceil(delta/5)
    leads=sorted({lo,hi})
    grids=features(inputs,leads)
    results={}
    # Interpolate the frozen +15-age mappings for real issue ages between five and ten minutes.
    # Outside this range only the endpoint mapping is available; retain the actual forecast lead.
    age_fraction=float(np.clip((age-5)/5,0,1))
    for key,field in (("reference","live"),("finalist","combined")):
        raw=float(np.interp(delta/5,leads,grids[field][:,Y,X]))
        maps=models[key]["maps"]
        if models[key]["spec"]["columns"] != [("live" if key=="reference" else "growth")]:
            raise ValueError("Unexpected frozen model")
        probs=[]
        for fitted_age in (5,10):
            m=maps[f"{fitted_age}/15"]
            standardized=np.clip((raw-m["mean"][0])/m["scale"][0],-10,10)
            probs.append(float(expit(m["beta"][0]+m["beta"][1]*standardized)))
        results[key]=probs[0]*(1-age_fraction)+probs[1]*age_fraction
    return results


def replay(rows, memo):
    data=fetch_gauge()
    models=json.loads((HERE/"lock.json").read_text())
    reasons=Counter(); attempts=[]; ages=[]; missing=[]
    for row in rows:
        issue=datetime.fromisoformat(row["issued"]).replace(tzinfo=LOCAL)
        if not row["scan"]:
            reasons[row["status"]]+=1
            continue
        scanned=datetime.fromisoformat(row["scan"]).replace(tzinfo=LOCAL)
        age=(issue-scanned).total_seconds()/60
        ages.append(age)
        if row["status"] in ("stale","unknown observation"):
            reasons[row["status"]]+=1;continue
        if age>15 or age<0:
            reasons["age outside 0–15 minutes"]+=1;continue
        keys=input_stamps(scanned.strftime("%Y%m%d%H%M"))
        if any(memo[k]["status"]!="ok" for k in keys):
            reasons["missing/unsupported archived radar"]+=1;continue
        target=(issue+15*MIN+timedelta(seconds=30)).replace(second=0,microsecond=0)
        probs=read_probabilities(scanned,issue,target,models)
        actual=data.get(target.astimezone(UTC))
        if actual is None:
            reasons["missing gauge label"]+=1
            missing.append(target.strftime("%H:%M"))
        attempts.append(dict(issued=issue.isoformat(),scan=scanned.isoformat(),target=target.isoformat(),
                             age=age,lead=int((target-scanned).total_seconds()/60),
                             y=None if actual is None else int(actual>0),**probs))
    with (CACHE/"replay.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(attempts[0]))
        writer.writeheader();writer.writerows(attempts)
    seen=set()
    paired=[r for r in attempts if r["y"] is not None]
    unique=[]
    for r in paired:
        if r["target"] not in seen:
            unique.append(r)
            seen.add(r["target"])
    metrics=lambda rs,n:np.mean([(r[n]-r["y"])**2 for r in rs])
    latest=max(t for t in data if t.astimezone(LOCAL).date()==issue.date()).astimezone(LOCAL)
    fetched=datetime.fromisoformat(json.loads((CACHE/"gauge/retrieved.json").read_text())).astimezone(LOCAL)
    out=["# Logged scan timing on 7 December 2026","",
         "Replay of rows logged from noon through 21:20:59 Jerusalem time. Each row uses its log timestamp as the issue-time proxy, its recorded radar scan, and only four input frames ending at that scan. Its gauge label is the minute ending at the nearest minute to 15 minutes after the log timestamp. The logger records a result after network work, so the request start time is unknown. These research probabilities were reconstructed afterwards at the coastal gauge location.",
         "",f"Of {len(rows)} log entries, {len(ages)} named a scan. The median named scan age was {np.median(ages):.1f} minutes, range {min(ages):.1f}–{max(ages):.1f}. Entries by logged status: "+", ".join(f"{k} {v}" for k,v in Counter(r["status"] for r in rows).items())+".",
         "",f"{len(attempts)} attempts had healthy operational observations, admissible age and all four archived inputs for both frozen models. {len(paired)} had a matching gauge observation, comprising {len(unique)} distinct target minutes, {sum(r['y'] for r in unique)} wet. Exclusions at each stage: "+", ".join(f"{k} {v}" for k,v in reasons.items())+".",
         "",f"The gauge was retrieved at {fetched:%H:%M:%S}, with available readings through {latest:%H:%M}. Missing matched targets: {', '.join(missing) if missing else 'none'}.",
         "","The radar models operate on five-minute forecast steps. For intermediate target minutes we linearly interpolated between the two bracketing projections from the same four input scans. The +15-minute calibration was fitted at scan ages of 5 and 10 minutes. We interpolate these probability mappings within that age range and hold the nearest mapping for older eligible scans. This explicit extension has no separate calibration claim.",
         "","| Matched cohort | Entries | Wet | Reference Brier | Finalist Brier | Mean reference / finalist |",
         "|---|---:|---:|---:|---:|---:|"]
    for name,rs in (("All matched entries",paired),("One per target minute, earliest log entry",unique),
                    ("Exact frozen lead (20 or 25 min), including seconds in log age", [r for r in paired if r["lead"] in (20,25)]),
                    ("Inside fitted age range (5–10 min)", [r for r in paired if 5<=r["age"]<=10])):
        if rs:out.append(f"| {name} | {len(rs)} | {sum(r['y'] for r in rs)} | {metrics(rs,'reference'):.6f} | {metrics(rs,'finalist'):.6f} | {np.mean([r['reference'] for r in rs]):.2%} / {np.mean([r['finalist'] for r in rs]):.2%} |")
    out += ["","This diagnostic measures publication timing and conditional availability on one date. Adjacent logger entries overlap in time. No comparative confidence interval or model decision is warranted from this day alone. The scored forecasts concern the coastal gauge. The recorded binary home forecasts refer to a different location and model.",
            "","[Per-attempt probabilities and labels](cache/live/replay.csv) · [Frozen log entries](cache/live/attempts.json) · [Frame retrieval outcomes](cache/live/frames.json)"]
    (HERE/"live-audit.md").write_text("\n".join(out)+"\n")
    print("\n".join(out[3:9]))


if __name__=="__main__":
    CACHE.mkdir(parents=True,exist_ok=True)
    all_rows=events()
    archive_rows=collect_frames(all_rows)
    replay(all_rows,archive_rows)
