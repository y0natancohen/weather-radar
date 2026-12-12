"""Check the registered sample using the same frozen model and radar field reader as spring 2026."""
import importlib.util
from collections import Counter
from datetime import timedelta
import json
from pathlib import Path
import sys
from hashlib import sha256
import numpy as np

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("spring_transfer",HERE.parent/"spring/spring_transfer.py")
study=importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)
start=study.datetime(2024,3,4,tzinfo=study.LOCAL).astimezone(study.timezone.utc)
end=study.datetime(2024,4,1,tzinfo=study.LOCAL).astimezone(study.timezone.utc)
study.START,study.END=start,end
obs=study.load_minutes(cache=HERE)
radar=HERE/"radar";radar.mkdir(exist_ok=True)
study.radar.ROOT=radar
t=start+40*study.MIN;selected=[]
while t<end:
    if t in obs and (obs[t]>0 or int.from_bytes(sha256(t.isoformat().encode()).digest()[:8],"big")*30<2**64):
        frames=[(t-m*study.MIN).astimezone(study.LOCAL).strftime("%Y%m%d%H%M") for m in (40,35,30,25)]
        selected.append(dict(target=t.isoformat(),day=t.astimezone(study.LOCAL).date().isoformat(),
                             y=int(obs[t]>0),w=1 if obs[t]>0 else 30,frames=frames))
    t+=5*study.MIN
if len(selected)!=json.loads((HERE/"availability.json").read_bytes())["sampled"]:raise ValueError("Registration mismatch")
keys=sorted({k for r in selected for k in r["frames"]})
log=HERE/"radar-status.jsonl";status={}
if log.exists():
    for line in log.read_text().splitlines():
        k,v=json.loads(line);status[k]=v
if any(v["status"] in ("403","429") for v in status.values()):raise RuntimeError("Prior archive refusal")
def get(requested):
    with log.open("a",buffering=1) as f:
        pending=[k for k in requested if k not in status or status[k]["status"] not in ("404","ok","unsupported")]
        for i in range(0,len(pending),48):
            for k,v in study.radar.transfer(pending[i:i+48]):
                status[k]=v;f.write(json.dumps([k,v])+"\n")
probe=[keys[(len(keys)-1)*i//7] for i in range(8)]
get(probe)
print("probes",Counter(status[k]["status"] for k in probe),flush=True)
if not any(status[k]["status"]=="ok" for k in probe):
    # One unavailable image rules out its complete quartet. Test latest images before requesting older ones.
    latest=sorted({r["frames"][-1] for r in selected})
    for attempt in range(3):
        get(latest)
    keys=sorted({k for r in selected if status[r["frames"][-1]]["status"]=="ok" for k in r["frames"]})
get(keys)
get(keys)
usable=[]
for r in selected:
    if not all(status.get(k,{}).get("status")=="ok" for k in r["frames"]):continue
    paths=tuple(radar/(k+".png") for k in r["frames"])
    if any(sha256(p.read_bytes()).hexdigest()!=status[k]["sha256"] for p,k in zip(paths,r["frames"])):raise ValueError("Frame mismatch")
    v=study.winter.point(paths)
    inp=[dict(horizon=15,growth=v[4],live=v[3])]
    r.update(growth=float(study.g.base(inp,"finalist")[0]),live=float(study.g.base(inp,"reference")[0]))
    usable.append(r)
out=dict(registered=len(selected),selected_wet=sum(r["y"] for r in selected),frame_status=Counter(v["status"] for v in status.values()),
         latest_status=Counter(status[r["frames"][-1]]["status"] for r in selected),matched=study.score(usable),cases=usable)
(HERE/"scores.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
print(out["frame_status"],out["matched"],flush=True)
