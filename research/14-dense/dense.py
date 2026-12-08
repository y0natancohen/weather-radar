"""Replay the frozen five-minute challenger on every five-minute target of February 12."""
from collections import Counter
from datetime import datetime, timedelta
import hashlib
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
WINTER = HERE.parent / "13-winter"
CACHE = HERE / "cache"
MODELS = ("growth", "live", "challenger")


def load_module(name):
    spec = spec_from_file_location("winter_" + name, WINTER / f"{name}.py")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


judge = load_module("judge")
acquire = load_module("acquire")
START = datetime(2025, 2, 12, tzinfo=judge.TZ)
MINUTE = timedelta(minutes=1)


def summarize(rows, weights):
    w = np.asarray(weights, float)
    y = np.asarray([r["y"] for r in rows], float)
    scores = {}
    sums = {}
    for name in MODELS:
        p = np.asarray([r["p_" + name] for r in rows])
        err = (p-y)**2
        sums[name] = float(w@err)
        scores[name] = dict(brier=sums[name]/float(w.sum()), nll=float(np.average(-np.log(np.where(y,p,1-p)), weights=w)),
                            mean_probability=float(np.average(p, weights=w)),
                            wet_contribution=float(w@(err*y)/w.sum()),
                            dry_contribution=float(w@(err*(1-y))/w.sum()))
    return dict(paired=len(y), wet=int(y.sum()), weighted_sum=float(w.sum()), observed=float(np.average(y,weights=w)),
                squared_error_sums=sums, scores=scores,
                gain=(sums["growth"]-sums["challenger"])/float(w.sum()),
                skill=1-sums["challenger"]/sums["growth"])


def run():
    cv2.setNumThreads(1)
    lock_path = judge.PHASE / "lock.json"
    if hashlib.sha256(lock_path.read_bytes()).hexdigest() != judge.LOCK_SHA256:
        raise ValueError("Five-minute model lock changed")
    manifest = json.loads((WINTER/"manifest.json").read_text())
    gauge_dir = WINTER/"cache/gauge"
    for name, digest in manifest["gauge_sha256"].items():
        if hashlib.sha256((gauge_dir/name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Gauge data changed: {name}")
    obs = judge.load_minutes(cache=gauge_dir)
    lock = json.loads(lock_path.read_text())
    original = {r["scan"]:r for r in manifest["rows"]}
    targets = [START + k*5*MINUTE for k in range(288)]
    scans = [(t-15*MINUTE).strftime("%Y%m%d%H%M") for t in targets]
    # The phase-13 helpers take their cache location from these module paths.
    acquire.HERE = judge.HERE = HERE
    acquire.CACHE = CACHE
    states = acquire.collect(scans)
    if any(s["status"] not in ("ok","404","unsupported") for s in states.values()):
        raise RuntimeError("Unresolved transient radar errors. Retry acquisition before scoring.")
    rows = []
    paired = []
    for t, scan in zip(targets,scans):
        label = obs.get(t)
        wet = int(label>0) if label is not None else None
        history = [obs.get(t-(25+j)*MINUTE) for j in range(60)]
        stratum = ("missing_target" if wet is None else "wet" if wet else
                   "dry_missing_history" if None in history else
                   "dry_recent_rain" if any(history) else "dry_no_recent_rain")
        supported = all(states[s]["status"]=="ok" for s in judge.input_stamps(scan))
        prior = original.get(scan)
        if prior and (prior["y"]!=wet or prior["stratum"]!=stratum or prior["supported"]!=supported):
            raise ValueError(f"Frozen sample disagrees for {scan}")
        row = dict(target=t.isoformat(),scan=scan,horizon=5,stratum=stratum,y=wet,
                   original_weight=(prior["weight"] if prior else None),supported=supported,
                   gauge_history=(None not in history),p_growth=None,p_live=None,p_challenger=None)
        rows.append(row)
        if supported and label is not None:
            row.update(judge.field(scan))
            paired.append(row)
    predictions = dict(growth=judge.trial.gauge.base(paired,"finalist"), live=judge.trial.gauge.base(paired,"reference"),
                       challenger=judge.trial.predict(paired,lock,obs,delay=20))
    for i, row in enumerate(paired):
        row.update({"p_"+k:float(v[i]) for k,v in predictions.items()})
    sampled = [r for r in paired if r["original_weight"] is not None]
    panels = dict(census=summarize(paired,np.ones(len(paired))),
                  original_sample=summarize(sampled,[r["original_weight"] for r in sampled]))
    old = json.loads((WINTER/"scores.json").read_text())["panels"]["weighted"]["metrics"]["wet_day_comparisons"]["2025-02-12"]
    if abs(old-panels["original_sample"]["gain"]) > 1e-10:
        raise ValueError("Original day score did not reproduce")
    def gain(row):
        y = row["y"]
        return (row["p_growth"]-y)**2-(row["p_challenger"]-y)**2
    worst = min(paired,key=gain)
    largest_sample_loss = min(sampled,key=lambda r:r["original_weight"]*gain(r))
    cases = {}
    for name, row in (("worst_census",worst),("worst_sample",largest_sample_loss)):
        target = datetime.fromisoformat(row["target"])
        cases[name] = dict(scan=row["scan"], target=row["target"], gain=gain(row),
                           nearby_mm=[obs.get(target+j*MINUTE) for j in range(-5,6)])
    report = dict(frozen_model_sha256=judge.LOCK_SHA256,scheduled=len(rows),observed=sum(r["y"] is not None for r in rows),
                  radar_supported=sum(r["supported"] for r in rows),wet_before_radar=sum(r["y"]==1 for r in rows),
                  frame_status=Counter(s["status"] for s in states.values()),panels=panels,cases=cases,rows=rows)
    acquire.radar.write_json(HERE/"dense.json",report)
    print(json.dumps({k:v for k,v in report.items() if k!="rows"}, indent=2))


if __name__ == "__main__":
    run()
