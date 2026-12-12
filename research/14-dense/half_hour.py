"""Replay the frozen +5 model on the first complete calendar week of study 13."""
from collections import Counter
from datetime import datetime, timedelta
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
WINTER = HERE.parent / "13-winter"
sys.path.insert(0, str(WINTER))
from importlib.util import module_from_spec, spec_from_file_location
import acquire
spec = spec_from_file_location("winter_judge", WINTER / "judge.py")
winter = module_from_spec(spec)
spec.loader.exec_module(winter)

CACHE = HERE / "calendar-cache"
START = datetime(2025, 1, 6, tzinfo=winter.TZ)
MINUTE = timedelta(minutes=1)


def fields(stamps):
    frames = [winter.radar_image(CACHE / "radar" / (s+".png")) for s in stamps]
    if any(f is None for f in frames):
        raise ValueError(f"Invalid supported frames {stamps}")
    if not any(mask.any() for mask, rank in frames):
        return dict(growth=0., lag5=0., live=0.)
    projected = winter.features(frames, (2, 3))
    return dict(growth=float(projected["combined"][1,winter.Y,winter.X]),
                lag5=float(projected["combined"][0,winter.Y,winter.X]),
                live=float(projected["live"][1,winter.Y,winter.X]))


def main():
    cv2.setNumThreads(1)
    lock_path = winter.PHASE / "lock.json"
    if hashlib.sha256(lock_path.read_bytes()).hexdigest() != winter.LOCK_SHA256:
        raise ValueError("Model lock has changed")
    lock = json.loads(lock_path.read_text())
    targets = [START + i*30*MINUTE for i in range(7*48)]
    scans = [(t-15*MINUTE).strftime("%Y%m%d%H%M") for t in targets]
    acquire.HERE = HERE
    acquire.CACHE = CACHE
    states = acquire.collect(scans)
    if any(s["status"] not in ("ok", "404", "unsupported") for s in states.values()):
        raise RuntimeError("Unresolved radar transfer")
    gauge_dir = WINTER / "cache/gauge"
    for name, digest in json.loads((WINTER/"manifest.json").read_text())["gauge_sha256"].items():
        if hashlib.sha256((gauge_dir/name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Changed gauge archive {name}")
    obs = winter.load_minutes(cache=gauge_dir)
    paired = []
    support = []
    for t, scan in zip(targets, scans):
        if winter.target(scan) != t:
            raise ValueError("Lead mismatch")
        stamps = winter.input_stamps(scan)
        usable = all(states[s]["status"]=="ok" for s in stamps)
        wet = int(obs[t]>0) if t in obs else None
        support.append(dict(target=t.isoformat(), scan=scan, radar=usable, y=wet))
        if usable and wet is not None:
            paired.append(dict(scan=scan, horizon=5, y=wet, w=1, **fields(stamps)))
    if not paired:
        raise ValueError("No paired forecasts on January calendar")
    trial = winter.trial
    pred = dict(growth=trial.gauge.base(paired,"finalist"), live=trial.gauge.base(paired,"reference"),
                challenger=trial.predict(paired,lock,obs,delay=20))
    _, history = trial.matrix(paired,obs,20)
    metrics = trial.gauge.evaluate(paired,pred,history,obs)
    y = np.array([r["y"] for r in paired])
    loss = np.column_stack([np.ones(len(y))]+[(pred[k]-y)**2 for k in ("growth","live","challenger")])
    blocks = np.zeros((4,4))
    groups = [(winter.target(r["scan"]).astimezone(winter.TZ).date()-START.date()).days//2 for r in paired]
    np.add.at(blocks, groups, loss)
    gain = winter.gain_intervals([blocks])
    metrics["gain_vs_growth"] = gain["reference"]
    metrics["gain_vs_live"] = gain["climatology"]
    result = dict(planned=len(scans), labelled=sum(r["y"] is not None for r in support),
                  wet_before_radar=sum(r["y"]==1 for r in support), supported=sum(r["radar"] for r in support),
                  paired=len(paired), history_supported=int(history.sum()), lock_sha256=winter.LOCK_SHA256,
                  frames=Counter(s["status"] for s in states.values()), scores=metrics, support=support)
    (HERE/"calendar.json").write_text(json.dumps(result, indent=2,allow_nan=False)+"\n")
    print({k:v for k,v in result.items() if k not in ("scores","support")}, flush=True)


if __name__ == "__main__":
    main()
