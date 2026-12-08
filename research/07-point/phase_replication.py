"""Independent fixed-calendar replication for three frozen exact-minute coastal forecasts."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime, timedelta
from functools import lru_cache
import gzip
import hashlib
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np

from observations import load_minutes
from predictors import features, image_fields, input_stamps, pixel, radar_image, UnsupportedFrame, X, Y
from panels import HERE, MIN, TZ
from tournament import predict

CACHE = HERE/"cache/replication"
GAUGE = CACHE/"gauge"
RADAR = CACHE/"radar"
DATES = {"january": ("2026-01-19","2026-02-01"), "march": ("2026-03-01","2026-03-15")}
PHASES = range(-2,3)
FMT = "%Y%m%d%H%M"
BASE = "https://ims.gov.il/sites/default/files/ims_data/map_images/IMSRadar4GIS/IMSRadar4GIS_"

def fetch_minutes():
    for left,right in DATES.values():
        a,b = map(datetime.fromisoformat, (left,right))
        while a < b:
            end = min(a+timedelta(days=7),b)
            key = f"{a:{FMT}}-{end:{FMT}}"
            path = GAUGE/("minute-"+key+".json.gz")
            if not path.exists():
                url = "https://ims.gov.il/en/envista_station_data_time_range/299/Rain_1_min/"+key.replace("-","/")+"/1/W/C/M/W"
                body = subprocess.check_output(["curl","-fsSL","--compressed","--max-time","45","--retry","3",url])
                rows = json.loads(body)["data"]["records"]
                if not rows or any(row["sid"]!="299" for row in rows):
                    raise ValueError(key)
                tmp = path.with_suffix(".temp")
                tmp.write_bytes(gzip.compress(body))
                tmp.replace(path)
            a = end
    return load_minutes(cache=GAUGE)


def design():
    obs = fetch_minutes()
    out = {}
    for name,(a,b) in DATES.items():
        start,end = [datetime.fromisoformat(s).replace(tzinfo=TZ).astimezone(UTC) for s in (a,b)]
        scan = start+15*MIN
        items = {}
        n = Counter()
        while scan+27*MIN < end:
            stamp = scan.astimezone(TZ).strftime(FMT)
            values = [obs.get(scan+(25+d)*MIN) for d in PHASES]
            if any(v is None for v in values):
                n["missing_minutes"]+=1
            else:
                wet = any(v>0 for v in values)
                n["all_wet" if wet else "all_dry"] += 1
                sample = int.from_bytes(hashlib.sha256(("offgrid-replication-v1/"+stamp).encode()).digest(),"big")*30 < 2**256
                if wet or sample:
                    n["sample_wet" if wet else "sample_dry"] += 1
                    items[stamp] = {"y":[int(v>0) for v in values],"w":1 if wet else 30}
            scan += 5*MIN
        out[name]={"counts":dict(n),"items":items}
    (CACHE/"design.json").write_text(json.dumps(out))
    return out


def obtain_images(frames):
    import round2_collect as archive
    archive.ROOT = RADAR
    known = {}
    for p in HERE.parents[1].rglob("????????????.png"):
        if p.parent != RADAR and p.stem.isdigit() and p.is_file():
            known[p.stem] = p.resolve()
    log = CACHE/"transfers.jsonl"
    memo = dict(json.loads(l) for l in log.read_text().splitlines()) if log.exists() else {}
    with log.open("a",buffering=1) as record:
        def save(key,status):
            memo[key]=status
            print(json.dumps([key,status]),file=record)
        for key in frames:
            if key in known and not (RADAR/(key+".png")).exists():
                (RADAR/(key+".png")).symlink_to(known[key])
        for attempt in range(3):
            pending = [k for k in frames if k not in memo or memo[k]["status"] not in ("ok","unsupported","404")]
            for idx in range(0,len(pending),100):
                cmd=["curl","--parallel","--parallel-max","1","--connect-timeout","4","--max-time","10","-s","-w","%{stderr}%{filename_effective} %{http_code} %{exitcode}\\n"]
                requested=set()
                for k in pending[idx:idx+100]:
                    path=RADAR/(k+".png")
                    if path.is_file():
                        save(k,archive.validate(k,path))
                    else:
                        requested.add(k)
                        cmd.extend(["-o",str(path.with_suffix(".part")),BASE+k+"_0.png"])
                if not requested:
                    continue
                with subprocess.Popen(cmd,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,text=True) as proc:
                    for line in proc.stderr:
                        name,code,exitcode=line.strip().rsplit(" ",2)
                        part=Path(name)
                        k=part.stem
                        requested.remove(k)
                        if code in ("429","403"):
                            proc.terminate()
                            raise RuntimeError(f"IMS declined archive request {code}")
                        if code=="200" and exitcode=="0":
                            save(k,archive.validate(k,part))
                        else:
                            part.unlink(missing_ok=True)
                            save(k,{"status":code if code!="200" else "transfer-error","exitcode":exitcode})
                if requested:
                    raise RuntimeError(f"Unaccounted transfer for {sorted(requested)}")
                print("cached",len(memo),"of",len(frames),flush=True)
    return memo


def collect():
    d=design()
    frames=sorted({k for v in d.values() for s in v["items"] for k in input_stamps(s)})
    known=obtain_images(frames)
    for sp,v in d.items():
        available=[s for s in v["items"] if all(known[k]["status"]=="ok" for k in input_stamps(s))]
        (CACHE/(sp+"-supported.json")).write_text(json.dumps(available))
    return d


def fields_at_scan(stamp):
    cv2.setNumThreads(1)
    inputs = [radar_image(RADAR/(s+".png")) for s in input_stamps(stamp)]
    if len(inputs)!=4 or any(s is None for s in inputs):
        raise ValueError(f"Missing cache frame {stamp}")
    if not any(np.any(m) for m,_ in inputs):
        return {"growth":[0.,0.,0.],"live":[0.,0.,0.]}
    b = features(inputs,(4,5,7))
    return {name:[float(v) for v in b[key][:,Y,X]] for name,key in (("growth","combined"),("live","live"))}


def evaluate(rows, ps, parts):
    from judge_point import gain_intervals
    y=np.array([r["y"] for r in rows]); w=np.array([r["w"] for r in rows]); n=len(rows)
    losses={k:(v-y)**2 for k,v in ps.items()}
    brier={k:float(np.average(v,weights=w)) for k,v in losses.items()}
    nll={k:float(np.average(-y*np.log(np.clip(v,1e-12,1))-(1-y)*np.log(np.clip(1-v,1e-12,1)),weights=w)) for k,v in ps.items()}
    blocks={}
    comparisons={}
    for ref in ("growth","live","nearest_growth"):
        for split in parts:
            a,b=map(datetime.fromisoformat,DATES[split])
            blocks[split]=np.zeros((((b-a).days+1)//2,4))
        for i,r in enumerate(rows):
            split=r["split"]
            day=(r["day"]-datetime.fromisoformat(DATES[split][0]).date()).days//2
            blocks[split][day]+=w[i]*np.array([1,losses[ref][i],losses[ref][i],losses["phase_radar"][i]])
        comparisons[ref]=gain_intervals(list(blocks.values()))["reference"]
    return dict(rows=n,scan_origins=len({r["scan"] for r in rows}),wet=int(y.sum()),
                wet_dates=len({r["day"] for r in rows if r["y"]}),weighted_wet=float(np.average(y,weights=w)),
                brier=brier,nll=nll,phase_vs=comparisons)


def score():
    lock=json.loads((HERE/"lock.json").read_text())
    phase=json.loads((HERE/"phase-model-lock.json").read_text())
    if phase["winner"]!="phase_radar" or lock["winner"]!="growth":
        raise ValueError("Model identity mismatch")
    design=json.loads((CACHE/"design.json").read_text())
    rows=[]
    coverage={}
    for split,ds in design.items():
        stamps=json.loads((CACHE/(split+"-supported.json")).read_text())
        fpath=CACHE/(split+"-fields.json")
        if fpath.exists():
            f=json.loads(fpath.read_text())
            if set(f)!=set(stamps):raise ValueError("Stale radar cache")
        else:
            with ProcessPoolExecutor(4) as pool:
                f=dict(zip(stamps,pool.map(fields_at_scan,stamps,chunksize=8),strict=True))
            fpath.write_text(json.dumps(f))
        c=Counter(ds["counts"])
        for stamp in stamps:
            design_row=ds["items"][stamp]
            c["supported_wet" if any(design_row["y"]) else "supported_dry"]+=1
            radar=f[stamp]
            scan=datetime.strptime(stamp,FMT)
            for minute,label in zip(PHASES,design_row["y"],strict=True):
                lead=25+minute
                v={name:float(np.interp(lead,[20,25,35],ls)) for name,ls in radar.items()}
                rows.append(dict(scan=stamp,phase=minute,split=split,age=10,horizon=15,lead=lead,w=design_row["w"],
                                 y=label,day=(scan+lead*MIN).date(),features=v,central_growth=radar["growth"][1]))
        coverage[split]=dict(c)
    actual=predict(rows,phase["model"])
    ps={"phase_radar":actual,"growth":predict(rows,lock["finalist"]),"live":predict(rows,lock["reference"]),
        "nearest_growth":predict([r|{"features":{"growth":r["central_growth"]}} for r in rows],lock["finalist"])}
    results={}
    for name,parts in (("january",["january"]),("march",["march"]),("pooled",list(DATES))):
        summaries={}
        for key,offsets in [("all",set(PHASES)),("off_grid",{-2,-1,1,2})]+[(str(d),{d}) for d in PHASES]:
            mask=np.array([r["split"] in parts and r["phase"] in offsets for r in rows])
            summaries[key]=evaluate([r for r,m in zip(rows,mask) if m],{k:p[mask] for k,p in ps.items()},parts)
        results[name]=summaries
    path=HERE/"phase-replication.json"
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [HERE/"lock.json",HERE/"phase-model-lock.json",CACHE/"design.json",*GAUGE.glob("*.gz")]}
    path.write_text(json.dumps({"coverage":coverage,"results":results,"hashes":hashes},indent=1,allow_nan=False))
    for name,r in results.items():
        print(name,r["all"]["nll"],r["all"]["phase_vs"]["growth"],r["off_grid"]["phase_vs"]["growth"],flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("action",choices=["collect","score"])
    action=ap.parse_args().action
    if action=="collect":collect()
    else:score()
