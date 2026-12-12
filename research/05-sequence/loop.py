"""Run and record a single decision in the sequential radar error study."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from models import CENTRAL
from study import HOME
from judge import metrics
from prepare import ROOT

OUT = HERE / "rounds"
CACHE = HERE / "cache"
INPUTS = ("combined","live","current","blur1","blur2","blur6","persistence","rank","speed","correction","vx","vy")
# Past frames are always ordered oldest first. Target frames are used only by audit and scoring.
def signal(name, f):
    if name == "core":
        return f["blur1"] - f["blur2"]
    if name == "fringe":
        return f["blur6"] - f["blur2"]
    if name == "history":
        return f["persistence"] - f["blur2"]
    if name == "decay":
        return np.minimum(f["correction"],0)
    if name == "intensity":
        return np.clip((f["rank"] - 4*f["blur2"]) / 4,-1,1)
    if name == "speed":
        return np.clip(f["speed"]/5,0,1) * (f["blur6"]-f["blur1"])
    if name == "stationary":
        occupancy = f["past"].mean(axis=-3,dtype=np.float32)
        return np.clip(1-f["speed"]/3,0,1) * (occupancy-f["blur2"])
    if name == "fading_tail":
        fading = np.clip(4*(f["persistence"]-f["blur2"]),0,1)
        return signal("departure",f)*fading
    if name in ("arrival","departure"):
        a = f["blur2"]
        yy,xx = np.indices(a.shape[-2:],dtype=np.float32)
        flat = lambda v: v.reshape((-1,*a.shape[-2:]))
        shifted = np.stack([cv2.remap(im, xx-.5*vx, yy-.5*vy, cv2.INTER_LINEAR,
                                      borderMode=cv2.BORDER_REPLICATE)
                            for im,vx,vy in zip(flat(a),flat(f["vx"]),flat(f["vy"]))]).reshape(a.shape)
        delta = shifted-a
        return np.maximum(delta,0) if name=="arrival" else np.minimum(delta,0)
    if name == "growing_fringe":
        growing = np.clip(4*(f["blur2"]-f["persistence"]),0,1)
        return np.clip(f["blur6"]-f["blur1"],0,1)*growing
    if name == "dry_slot":
        # Preserve a projected dry slot only if the preceding transported mask also supports it.
        return -np.clip(f["blur6"]-f["blur1"],0,1) * np.clip(1-f["persistence"],0,1)
    if name == "connected":
        # A three-pixel morphological opening removes narrow links and isolated flecks.
        a = f["current"]
        batch = a.reshape((-1, *a.shape[-2:]))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3))
        opened = np.stack([cv2.morphologyEx(v,cv2.MORPH_OPEN,kernel) for v in batch]).reshape(a.shape)
        return opened-a
    raise ValueError(name)


def predict(f, chain, minute):
    score = f["combined"].copy()
    strength = np.interp(minute,[10,15,30,60],[0.,1.,1.,.5])
    if strength:
        for name, amplitude in chain:
            score = np.clip(score + np.float32(strength*amplitude)*signal(name,f),0,1)
    return score


def read_chain():
    files = sorted(OUT.glob("[0-9][0-9].json"))
    return json.loads(files[-1].read_text())["chain"] if files else []


def bank():
    folder = CACHE / "dev15"
    files = sorted((CACHE/"dev").glob("*.npz"))
    if not (CACHE/"dev"/"index.json").exists():
        raise ValueError("Incomplete development cache")
    folder.mkdir(exist_ok=True)
    missing = [k for k in (*INPUTS,"past","sequence") if not (folder/(k+".npy")).exists()]
    if missing or not (folder/"ready").exists():
        mats = {}
        for i,p in enumerate(files):
            with np.load(p) as data:
                for k in (missing or (*INPUTS,"past","sequence")):
                    v = data["truth"] if k=="sequence" else data[k] if k=="past" else data[k][2]
                    if k not in mats:
                        mats[k] = np.lib.format.open_memmap(folder/(k+".npy"),mode="w+",dtype=v.dtype,shape=(len(files),*v.shape))
                    mats[k][i] = v
        del mats
        (folder/"ready").write_text(str(len(files)))
    return {p.stem:np.load(p,mmap_mode="r") for p in folder.glob("*.npy")}, files


def counts15(pred, truth, ix):
    model, obs = pred[ix], truth[ix]
    result = []
    for mask in (CENTRAL,~CENTRAL):
        a,b = model[:,mask],obs[:,mask]
        hit = np.count_nonzero(a & b)
        result.append([int(hit),int(np.count_nonzero(a)-hit),int(np.count_nonzero(b)-hit)])
    return result


def scores(pred,truth,ix):
    zones = counts15(pred,truth,ix)
    c,o = [h/(h+fp+fn) for h,fp,fn in zones]
    return {"weighted":.6*c+.4*o,"central":c,"counts":zones}


def diagnostic(f, score, name=None):
    wet = f["sequence"][:,2].astype(bool)
    pred = score >= np.float32(.35)
    base = np.broadcast_to(CENTRAL,pred.shape)
    x = signal(name,f) if name else None
    result = {}
    for label,mask in (("FP",pred & ~wet),("FN",~pred & wet)):
        mask = mask & base
        n = int(mask.sum())
        frames = [*[f["past"][:,j] for j in range(4)],*[f["sequence"][:,j] for j in range(5)]]
        row = {"n":n,"wet_fraction":[round(float(im[mask].mean()),4) for im in frames]}
        if x is not None:
            near = mask & (np.abs(score-.35)<=.12)
            row.update(signal_mean=float(x[mask].mean()),near_signal_mean=float(x[near].mean()),near_count=int(near.sum()))
        result[label] = row
    return result


def run(name, description, amplitudes):
    f,files = bank()
    chain = read_chain()
    parent = predict(f,chain,15)
    truth = f["sequence"][:,2].astype(bool)
    days = np.array([(datetime.strptime(p.stem,"%Y%m%d%H%M")-datetime(2025,11,24)).days for p in files])
    groups = [slice(None), days<14, days>=14]
    def evaluate(score):
        return [scores(score>=np.float32(.35),truth,ix) for ix in groups]
    incumbent = evaluate(parent)
    audit = diagnostic(f,parent,name)
    x = signal(name,f)
    trials = []
    for a in amplitudes:
        candidate = np.clip(parent + np.float32(a)*x,0,1)
        values = evaluate(candidate)
        gains = [v["weighted"]-b["weighted"] for v,b in zip(values,incumbent)]
        ok = gains[0]>=.0005 and min(gains[1:])>=-.003 and values[0]["central"]>=incumbent[0]["central"]
        trials.append(dict(amplitude=a,score=values[0],gains=gains,eligible=bool(ok)))
    best = max(trials,key=lambda t:(t["eligible"],t["score"]["weighted"],-abs(t["amplitude"])))
    if best["eligible"]:
        chain.append([name,best["amplitude"]])
    new_score = predict(f,chain,15)
    i = len(list(OUT.glob("[0-9][0-9].json")))+1
    row = dict(round=i,name=name,hypothesis=description,parent=incumbent[0],before=audit,trials=trials,best=best,
               chain=chain,after=diagnostic(f,new_score),code_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               n_cases=len(files),utc=datetime.now().astimezone().isoformat())
    with (OUT/f"{i:02}.json").open("x") as fh:
        json.dump(row,fh,indent=2)
    print(json.dumps({"round":i,"name":name,"winner":best,"diagnostic":audit,"after":row["after"]}))
    return row


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("hypothesis")
    ap.add_argument("amplitudes",nargs="+",type=float)
    args=ap.parse_args()
    run(args.name,args.hypothesis,args.amplitudes)
