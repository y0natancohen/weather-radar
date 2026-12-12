"""Recover missing older radar inputs for the frozen selection comparison."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np
import revision as rev

sys.path.insert(0,str(rev.RESEARCH/"15-census"))
import acquire as archive

FOLDER=rev.HERE/"work/supplement"
TERMINAL={"ok","404","unsupported"}


def main():
    FOLDER.mkdir(parents=True,exist_ok=True)
    archive.RADAR=archive.radar.ROOT=FOLDER
    lockfile=rev.HERE/"revision-lock.json"
    lock=json.loads(lockfile.read_text())
    obs=rev.trial.load_minutes(rev.POINT/"cache/gauge")
    dirs=[*rev.RADAR_FOLDERS,*rev.ENRICHED,rev.POINT/"cache/radar",rev.POINT/"cache/replication/radar"]
    dirs.extend(sorted(rev.RESEARCH.glob("*/cache/radar")))
    files=rev.index_images(dirs)
    rows,p,older,paired=rev.inputs("selection",obs,files)
    original=rev.score((rows,p,older,paired),lock["coeff"],obs)
    saved=json.loads((rev.HERE/"revision-scores.json").read_text())["selection"]
    if original["groups"]!=saved["groups"] or original["scores"]!=saved["scores"]:
        raise ValueError("Original dataset changed")
    start=rev.PERIODS["selection"][0].replace("-","")+"0000"
    scans={r["prior"]:rev.input_stamps(r["prior"]) for r,ok in zip(rows,paired) if not ok}
    scans={s:keys for s,keys in scans.items() if keys and keys[0]>=start}
    required=set(k for keys in scans.values() for k in keys)
    state=archive.seed(required)
    # Never spend requests on siblings of an already terminal failed frame.
    needed={k for keys in scans.values() if all(state.get(i,{}).get("status") not in ("404","unsupported") for i in keys) for k in keys}
    statuses=Counter(s["status"] for s in state.values())
    log=FOLDER/"transfers.jsonl"
    if log.exists():
        for key,s in map(json.loads,log.read_text().splitlines()):
            if s["status"] in ("403","429"):
                raise RuntimeError("Previous requests rate-limited")
            if s["status"]!="ok" or ((FOLDER/(key+".png")).is_file() and archive.digest(FOLDER/(key+".png"))==s["sha256"]):
                state[key]=s
    print("Missing origins",len(scans),"required frames",len(required),"seed states",dict(statuses),"fetch",len(needed-state.keys()),flush=True)
    with log.open("a",buffering=1) as stream:
        for _ in range(3):
            pending=sorted(k for k in needed if k not in state or state[k]["status"] not in TERMINAL)
            for i in range(0,len(pending),48):
                for k,s in archive.radar.transfer(pending[i:i+48]):
                    stream.write(json.dumps([k,s])+"\n")
                    state[k]=s
    supplemented=dict(files)
    supplemented.update({k:FOLDER/(k+".png") for k,s in state.items() if s["status"]=="ok"})
    corrected=rev.inputs("selection",obs,supplemented)
    updated=rev.score(corrected,lock["coeff"],obs)
    filled=corrected[3]&~paired
    result=dict(lock_sha256=sha256(lockfile.read_bytes()).hexdigest(),prior_pairs=int(paired.sum()),now_paired=int(corrected[3].sum()),
                recovered=int(filled.sum()), recovered_wet=int(sum(r["y"] for r,eligible in zip(rows,filled) if eligible)),
                initial_seed=dict(statuses),frame_states=dict(Counter(s["status"] for s in state.values())),
                requests=len(log.read_text().splitlines()),original_brier=original["scores"]["challenger"]["brier"],selection=updated)
    (rev.HERE/"filled-selection.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print("Recovered",result["recovered"],"skill",updated["gain_vs_growth"]["brier_skill"],flush=True)


if __name__=="__main__":
    main()
