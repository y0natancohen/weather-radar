"""Replay the two frozen gauge-minute models on forward radar archives."""
from concurrent.futures import ProcessPoolExecutor
import csv
from datetime import date, timedelta
import fcntl
import gzip
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
CENSUS = RESEARCH / "15-census"
sys.path.insert(0, str(RESEARCH/"14-dense"))
import storm

# The radar and verification research directories used different modules named judge.
sys.modules.pop("judge")
spec = spec_from_file_location("winter_point_extractor", CENSUS / "forecast.py")
winter = module_from_spec(spec)
spec.loader.exec_module(winter)
from five_minute import features, radar_image

CACHE = HERE / "cache"
WORK = HERE / "work"
PERIODS = {"january": (date(2026,1,19), date(2026,2,1)),
           "march": (date(2026,3,1), date(2026,3,16))}
LOCKS = {RESEARCH/"07-point/lock.json": "56cc479e519b2660838368dedca3331f961a5be6bef00cbb672ed4816f501f7f",
         RESEARCH/"12-departure/lock.json": winter.LOCK_SHA256,
         RESEARCH/"14-dense/lock.json": "72b0de4e99ae2cbb72bc74cf3b051c43c646855a303c871039cd8d79f0e06f6e"}
RAW = ("live5","lag5","growth5","live15","growth15","lag15")
COLUMNS = ("period","scan","supported","history",*RAW,*(name+str(h) for h in (5,15) for name in
           ("target","eligible","y","p_growth","p_live","p_challenger")))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def field(scan):
    return winter.point(tuple(CACHE/"radar"/(s+".png") for s in winter.input_stamps(scan)))


def single_thread():
    winter.cv2.setNumThreads(1)


def canonical_check(rows):
    # Include the strongest echo available on each day to catch projection or coordinate errors.
    selected = max(rows, key=lambda r: max(r[k] for k in RAW))
    frames = [radar_image(CACHE/"radar"/(s+".png")) for s in winter.input_stamps(selected["scan"])]
    projected = features(frames,(2,3,4,5))
    at = lambda k, i: float(projected[k][i,winter.Y,winter.X])
    canonical = [at("live",1),at("combined",0),at("combined",1),at("live",3),at("combined",3),at("combined",2)]
    computed = np.array([selected[k] for k in RAW])
    np.testing.assert_allclose(computed, canonical, rtol=1.e-6, atol=2.e-7)
    return float(np.max(np.abs(computed-canonical)))


def daily(path, obs, pool, departure, block, cache_key):
    manifest_hash = digest(path)
    dest = WORK / path.name
    if dest.is_file():
        saved = json.loads(dest.read_text())
        if saved["manifest_sha256"] == manifest_hash and saved["cache_key"] == cache_key:
            return
    packet = json.loads(path.read_text())
    records = []
    for row in packet["rows"]:
        scan, period = row["scan"], row["period"]
        first,last = PERIODS[period]
        issue = storm.g.issue_time(scan)
        history = all(issue-(20+j)*winter.MINUTE in obs for j in range(60))
        record = dict(period=period,scan=scan,supported=int(row["supported"]),history=int(history))
        for h in (5,15):
            target = (issue+h*winter.MINUTE).astimezone(winter.TZ)
            eligible = first <= target.date() < last
            record[f"eligible{h}"] = int(eligible)
            record[f"target{h}"] = target.isoformat()
            amount = obs.get(target) if eligible else None
            record[f"y{h}"] = int(amount>0) if amount is not None else None
        if not record["eligible5"] or record["y5"] != row["y"]:
            raise ValueError(f"Five-minute archive label differs at {scan}")
        records.append(record)
    supported = [r for r in records if r["supported"]]
    values = pool.map(field,(r["scan"] for r in supported), chunksize=16)
    for r, vector in zip(supported,values,strict=True):
        r.update(zip(RAW,vector,strict=True))
    error = canonical_check(supported) if supported else None
    for h in (5,15):
        selected = [r for r in supported if r[f"eligible{h}"]]
        if not selected:
            continue
        inputs = [dict(scan=r["scan"],horizon=h,lag5=r[f"lag{h}"],live=r[f"live{h}"],growth=r[f"growth{h}"]) for r in selected]
        growth = storm.g.base(inputs,"finalist")
        live = storm.g.base(inputs,"reference")
        if h == 5:
            challenger = storm.dep.predict(inputs,departure,obs,delay=20)
        else:
            x, _ = storm.dep.matrix(inputs,obs,20)
            q = storm.dep.forecast(x,inputs,block["raw_params"],storm.bounded.FAMILY)
            challenger = storm.predict(block["winner"],block["beta"][str(h)],growth,q)
        for r,p1,p2,p3 in zip(selected,growth,live,challenger,strict=True):
            r.update({f"p_growth{h}":float(p1),f"p_live{h}":float(p2),f"p_challenger{h}":float(p3)})
    temp = dest.with_suffix(".part")
    temp.write_text(json.dumps(dict(cache_key=cache_key,manifest_sha256=manifest_hash,canonical_max_error=error,rows=records), allow_nan=False))
    temp.replace(dest)
    print(path.stem,len(supported),len(records),error,flush=True)


def run():
    for lock, expected in LOCKS.items():
        if digest(lock) != expected:
            raise ValueError(f"Model lock mismatch: {lock}")
    paths = [CACHE/"days"/((start+timedelta(days=i)).strftime("%Y%m%d")+".json")
             for start,end in PERIODS.values() for i in range((end-start).days)]
    while not any(p.exists() for p in paths):
        time.sleep(3)
    gauge = CACHE/"gauge"
    hashes = {p.name:digest(p) for p in gauge.glob("minute-*.json.gz")}
    obs = winter.load_minutes(cache=gauge)
    departure = json.loads((RESEARCH/"12-departure/lock.json").read_text())
    block = json.loads((RESEARCH/"14-dense/lock.json").read_text())
    cache_key = sha256((digest(Path(__file__))+str(sorted(hashes.items()))+digest(CENSUS/"forecast.py")).encode()).hexdigest()
    waiting = set(paths)
    single_thread()
    with ProcessPoolExecutor(4,initializer=single_thread) as pool:
        while waiting:
            ready = sorted(p for p in waiting if p.exists())
            if not ready:
                time.sleep(3)
            for p in ready:
                daily(p,obs,pool,departure,block,cache_key)
                waiting.remove(p)
    while not (HERE/"manifest.json").exists():
        time.sleep(2)
    manifest=json.loads((HERE/"manifest.json").read_text())
    if hashes != manifest["gauge_sha256"]:
        raise ValueError("Gauge files changed during acquisition")
    temp = WORK/"forecasts.part.gz"
    count = 0
    with gzip.open(temp,"wt",newline="") as stream:
        writer=csv.DictWriter(stream,COLUMNS)
        writer.writeheader()
        for p in paths:
            shard=json.loads((WORK/p.name).read_text())
            if digest(p) != shard["manifest_sha256"] or manifest["day_sha256"][p.name] != shard["manifest_sha256"]:
                raise ValueError(f"Replaced daily manifest: {p}")
            writer.writerows(shard["rows"])
            count += len(shard["rows"])
    if count != 8030:
        raise ValueError(f"Incomplete clock: {count}")
    temp.replace(HERE/"predictions.csv.gz")
    print("Forward clock complete",count,flush=True)


if __name__ == "__main__":
    WORK.mkdir(exist_ok=True)
    with (WORK/"forecast.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        run()
