"""Test coastal probability mappings at the Bet Dagan gauge and its own radar pixel."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from datetime import UTC, datetime, timedelta, timezone
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np

from panels import AGES, HERE, HORIZONS, LEADS, MIN, PERIODS, TZ
from predictors import CENTER, HALF_SCORE, X as COAST_X, Y as COAST_Y, features, input_stamps, pixel, radar_image
from tournament import predict
from weather import ground_rows

STATION = "212"
COORDINATES = (32.0073, 34.8138)
PX, PY = pixel(*COORDINATES)
X, Y = PX - CENTER[0] + HALF_SCORE, PY - CENTER[1] + HALF_SCORE
if (X,Y) == (COAST_X,COAST_Y) or not (0 <= X < HALF_SCORE*2 and 0 <= Y < HALF_SCORE*2):
    raise ValueError("Incorrect station pixel")
CACHE = HERE / "cache/inland"
SPLITS = ("february", "november")


def request(bounds):
    a,b = bounds
    filename = f"minute-{a:%Y%m%d%H%M}-{b:%Y%m%d%H%M}.json.gz"
    path = CACHE/filename
    if not path.exists():
        url = f"https://ims.gov.il/en/envista_station_data_time_range/{STATION}/Rain_1_min/{a:%Y%m%d%H%M}/{b:%Y%m%d%H%M}/1/W/C/M/W"
        data = subprocess.check_output(["curl","-fsSL","--retry","3","--max-time","60",url])
        rows = json.loads(data)["data"]["records"]
        if not all(r["sid"] == STATION and "Bet Dagan" in r["sname"] for r in rows):
            raise ValueError(f"Wrong station in {filename}")
        temp = path.with_suffix(".tmp")
        temp.write_bytes(gzip.compress(data))
        temp.replace(path)
    return path


def inland_observations(split_names=tuple(PERIODS), *, audit=False):
    CACHE.mkdir(parents=True,exist_ok=True)
    intervals = []
    for split in split_names:
        a,b = map(datetime.fromisoformat, PERIODS[split])
        while a < b:
            end = min(b, a+timedelta(days=7))
            intervals.append((a,end))
            a = end
    out = {}
    with ThreadPoolExecutor(2) as pool:
        for path in pool.map(request,intervals):
            for r in json.loads(gzip.decompress(path.read_bytes()))["data"]["records"]:
                if r["sid"] != STATION:
                    raise ValueError(path)
                when = datetime.fromisoformat(r["orig_winter_date"])
                if when.second or when.microsecond or when.utcoffset() != timedelta(hours=2):
                    raise ValueError(f"Unexpected timestamp {when}")
                when = when.astimezone(UTC)
                value = r["Rain_1_min"]
                if value in (None, "-"):
                    continue
                if not isinstance(value,(float,int)) or not np.isfinite(value) or value < 0:
                    raise ValueError(value)
                if when in out and out[when] != value:
                    raise ValueError(f"Conflicting gauge values at {when}")
                out[when] = value
    known = dict(out)
    counts = {name: Counter() for name in split_names}
    for split in split_names:
        a,b = [datetime.fromisoformat(s).replace(tzinfo=TZ).astimezone(UTC) for s in PERIODS[split]]
        end = a+10*MIN
        while end <= b:
            key = "54/"+end.astimezone(timezone(timedelta(hours=2))).strftime("%Y%m%d%H%M")
            value = ground_rows().get(key, {}).get("Rain")
            block = [end-i*MIN for i in range(10)]
            tips = [out[t] for t in block if t in out]
            c = counts[split]
            if value in (None, "-"):
                c["missing_10m"] += 1
            elif abs(float(value)-sum(tips)) <= 1e-5:
                c["matched_wet" if value else "matched_dry"] += 1
                for t in block:
                    if t not in known:
                        known[t] = 0.
                        c["inferred_dry_minutes"] += 1
            else:
                c["mismatched_wet" if value else "mismatched_dry"] += 1
                c["unknown_minutes_in_mismatches"] += 10-len(tips)
            end += 10*MIN
        counts[split]["explicit_wet_minutes"] = sum(v>0 for t,v in out.items() if a<t<=b)
        counts[split]["explicit_dry_minutes"] = sum(v==0 for t,v in out.items() if a<t<=b)
    return (known,counts) if audit else known


def fields_at_station(scan):
    cv2.setNumThreads(1)
    inputs = [radar_image(HERE/"cache/radar"/(s+".png")) for s in input_stamps(scan)]
    if any(s is None for s in inputs) or len(inputs)!=4:
        raise ValueError(f"Invalid supported input at {scan}")
    if any(np.any(mask) for mask,_ in inputs):
        f = features(inputs,tuple(k//5 for k in LEADS))
        return [[float(f[name][i,Y,X]) for name in ("live","combined")] for i in range(len(LEADS))]
    return [[0.,0.] for k in LEADS]


def summarize(rows, reference, finalist, days):
    w = np.array([r["w"] for r in rows])
    y = np.array([r["y"] for r in rows])
    wet_dates = {r["day"] for r in rows if r["y"]}
    scores = [float(np.average((p-y)**2, weights=w)) for p in (reference,finalist)]
    nll = [float(np.average(-y*np.log(np.clip(p,1e-12,1))-(1-y)*np.log(np.clip(1-p,1e-12,1)),weights=w)) for p in (reference,finalist)]
    blocks = np.zeros((sum(len(v)//2 for v in days.values()), 2))
    starts = {}
    first = 0
    for name,dates in days.items():
        starts[name] = first
        first += len(dates)//2
    for r,weight,a,b in zip(rows,w,reference,finalist):
        j = starts[r["split"]] + days[r["split"]].index(r["day"])//2
        blocks[j] += [weight*((a-r["y"])**2-(b-r["y"])**2),weight]
    rng = np.random.default_rng(20261207)
    draws = np.zeros((4000,2))
    for name,dates in days.items():
        n = len(dates)//2
        idx = starts[name]+rng.integers(0,n,size=(4000,n))
        draws += blocks[idx].sum(axis=1)
    gain_interval = np.quantile(draws[:,0]/draws[:,1],[.025,.975])
    return dict(n=len(rows), wet=int(y.sum()), wet_dates=len(wet_dates), population_weight=int(w.sum()),
                weighted_wet=float(np.average(y,weights=w)), brier_reference=scores[0],
                brier_finalist=scores[1], brier_skill=1-scores[1]/scores[0], gain_interval=gain_interval.tolist(),
                nll_reference=nll[0],nll_finalist=nll[1])


def main():
    lockfile = HERE/"lock.json"
    lock = json.loads(lockfile.read_text())
    if lock["finalist"]["spec"]["columns"] != ["growth"] or lock["reference"]["spec"]["columns"] != ["live"]:
        raise ValueError("Expected the frozen point growth and live mappings")
    obs, audit = inland_observations(SPLITS, audit=True)
    info = {"coordinates":COORDINATES,"pixels_xy":{"bet_dagan":[int(X),int(Y)],"coast":[int(COAST_X),int(COAST_Y)]},
            "station":STATION,"reconciliation":audit,"sha256_lock":hashlib.sha256(lockfile.read_bytes()).hexdigest(),"results":{}}
    all_rows = []
    dates = {}
    for split in SPLITS:
        a,b = map(datetime.fromisoformat,PERIODS[split])
        dates[split] = [(a+timedelta(days=i)).date().isoformat() for i in range((b-a).days)]
        weights = json.loads((HERE/(split+"-design.json")).read_text())["weights"]
        stamps = json.loads((HERE/(split+"-supported.json")).read_text())
        path = CACHE/(split+"-radar.json")
        if path.exists():
            extracted = json.loads(path.read_text())
            if sorted(extracted)!=sorted(stamps):
                raise ValueError("Cached sample does not match supported panel")
        else:
            with ProcessPoolExecutor(4) as pool:
                extracted = dict(zip(stamps,pool.map(fields_at_station,stamps,chunksize=10),strict=True))
            path.write_text(json.dumps(extracted))
        for stamp,values in extracted.items():
            scan = datetime.strptime(stamp,"%Y%m%d%H%M").replace(tzinfo=TZ)
            for lead,(live,growth) in zip(LEADS,values,strict=True):
                timestamp = scan.astimezone(UTC)+lead*MIN
                if timestamp not in obs:
                    continue
                for age in AGES:
                    horizon = lead-age
                    if horizon in HORIZONS:
                        all_rows.append(dict(split=split,scan=stamp,lead=lead,day=scan.date().isoformat(),w=weights[stamp],
                                             features=dict(live=live,growth=growth),age=age,horizon=horizon,y=int(obs[timestamp]>0)))
        print(split, len(stamps),flush=True)
    for name in (*SPLITS,"both"):
        out = info["results"][name]={}
        split_days = dates if name=="both" else {name:dates[name]}
        for age in AGES:
            for horizon in HORIZONS:
                rows = [r for r in all_rows if r["split"] in split_days and r["age"]==age and r["horizon"]==horizon]
                out[f"{age}/{horizon}"] = summarize(rows,predict(rows,lock["reference"]),predict(rows,lock["finalist"]),split_days)
    (HERE/"second-station.json").write_text(json.dumps(info,indent=2,allow_nan=False))
    for n,rows in info["results"].items():
        print(n,rows["10/15"],flush=True)


if __name__=="__main__":
    main()
