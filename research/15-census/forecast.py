"""Replay the frozen five-minute model on verified daily IMS frames."""
from concurrent.futures import ProcessPoolExecutor
import csv
from datetime import date, timedelta
from functools import lru_cache
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
sys.path.insert(0, str(RESEARCH / "12-departure"))
from five_minute import LOCK_SHA256, TZ, X, Y, input_stamps, load_minutes, trial
from features import LEADS, PARAM
from models import GRID, image_fields
from round2_variants import _flow, _sample

WORK = HERE / "work"
CACHE = HERE / "cache"
WINTER = RESEARCH / "13-winter"
MINUTE = timedelta(minutes=1)
MODELS = ("p_growth", "p_live", "p_challenger")
COLUMNS = ("scan","target","y","stratum","weighted","weight","calendar","supported","history",*MODELS,"live5","growth5","lag5","live15","growth15","lag15")
GAIN, WIDTH = PARAM[2, :2]
if tuple(LEADS[:3]) != (1,2,3) or PARAM[1,0] != 0 or PARAM[1,1] != 2 or WIDTH != 4:
    raise ValueError("Unexpected frozen radar parameters for the second or third projection step")
OFFSETS = np.arange(-16, 17, dtype=np.float32)
PATCH_X, PATCH_Y = np.meshgrid(float(GRID[X]) + OFFSETS, float(GRID[Y]) + OFFSETS)


@lru_cache(maxsize=16)
def mask(path):
    return image_fields(path)[0]


@lru_cache(maxsize=6)
def velocity(paths):
    return _flow([mask(p) for p in paths])


def point(paths):
    latest, previous = mask(paths[-1]), mask(paths[-2])
    # The five-step paths move by at most 50 pixels. The residual may extend
    # another 12 pixels for smoothing, 10 for the prior flow, and two for interpolation.
    y, x = GRID[Y], GRID[X]
    neighborhood = np.s_[y-80:y+81, x-80:x+81]
    if not np.any(latest[neighborhood]) and not np.any(previous[neighborhood]):
        return (0.,) * 6
    flow = velocity(paths[1:])
    vx, vy = velocity(paths[:-1])
    yy, xx = np.indices(latest.shape, dtype=np.float32)
    old = _sample(previous.astype(np.float32), xx-vx, yy-vy)
    residual = cv2.GaussianBlur(latest-old, (0,0), 3.)
    px, py = PATCH_X.copy(), PATCH_Y.copy()
    current = latest.astype(np.float32)
    values = {}
    for step in range(1,6):
        dx, dy = (_sample(v, px, py) for v in flow)
        px -= dx
        py -= dy
        if step < 2:
            continue
        projected = _sample(current, px, py)
        live = cv2.GaussianBlur(projected, (0,0), 2)[16,16]
        gain, width = [np.interp(step, LEADS, p) for p in PARAM.T[:2]]
        if gain:
            shifted = _sample(residual, px[16:17,16:17], py[16:17,16:17])
            correction = shifted * 2**(-(step-1)/3)
            base = cv2.GaussianBlur(projected, (0,0), width)[16:17,16:17]
            combined = np.clip(base + float(gain)*correction, 0, 1)[0,0]
        else:
            combined = live
        values[step] = float(live), float(combined)
    return values[3][0], values[2][1], values[3][1], values[5][0], values[5][1], values[4][1]


def field(scan):
    paths = tuple(CACHE/"radar"/(s+".png") for s in input_stamps(scan))
    return point(paths)


def limited_threads():
    cv2.setNumThreads(1)


def daily(path, obs, lock, pool):
    manifest = json.loads(path.read_text())
    manifest_hash = sha256(path.read_bytes()).hexdigest()
    day_file = WORK / path.name
    if day_file.exists() and json.loads(day_file.read_text())["manifest_sha256"] == manifest_hash:
        return
    paired, output = [], []
    for r in manifest["rows"]:
        issue = trial.gauge.issue_time(r["scan"])
        target = issue + 5*MINUTE
        value = obs.get(target)
        history = all(issue-(20+j)*MINUTE in obs for j in range(60))
        if r["y"] != (int(value > 0) if value is not None else None):
            raise ValueError(f"Unexpected gauge label at {target}")
        row = {k:r[k] for k in ("scan","y","weight","stratum")}
        row.update({k:int(r[k]) for k in ("weighted","calendar","supported")})
        row.update(target=target.astimezone(TZ).isoformat(), history=int(history))
        if row["supported"]:
            paired.append(row)
        output.append(row)
    if paired:
        fields = pool.map(field, (r["scan"] for r in paired), chunksize=16)
        inputs = []
        for r, (live,lag5,growth,live15,growth15,lag15) in zip(paired,fields,strict=True):
            inputs.append(dict(scan=r["scan"],horizon=5,live=live,lag5=lag5,growth=growth))
            r.update(live5=live,growth5=growth,lag5=lag5,live15=live15,growth15=growth15,lag15=lag15)
        predictions = (trial.gauge.base(inputs,"finalist"), trial.gauge.base(inputs,"reference"),
                       trial.predict(inputs, lock, obs, delay=20))
        for row, probabilities in zip(paired,zip(*predictions),strict=True):
            row.update(zip(MODELS, probabilities))
    temp = day_file.with_suffix(".tmp")
    temp.write_text(json.dumps(dict(manifest_sha256=manifest_hash,rows=output), allow_nan=False))
    temp.replace(day_file)
    print(path.stem, len(output), len(paired), flush=True)


def finalize(paths):
    rows = [r for p in paths for r in json.loads((WORK / p.name).read_text())["rows"]]
    index = {r["scan"]:r for r in rows}
    if len(index) != len(rows) or len(rows) != 16111:
        raise ValueError("Unexpected census origin count")
    baseline = json.loads((RESEARCH / "14-dense/dense.json").read_text())
    comparisons = []
    for prior in baseline["rows"]:
        r = index[prior["scan"]]
        if prior["supported"] != bool(r["supported"]):
            raise ValueError("February replay availability changed")
        if r["supported"]:
            comparisons.append(max(abs(r[k]-prior[k]) for k in MODELS))
    if max(comparisons) > 1e-7:
        raise ValueError(f"February replay diverges by {max(comparisons)}")
    winter = json.loads((WINTER / "scores.json").read_text())["panels"]["weighted"]
    supported = [r for r in rows if r["weighted"] and r["supported"] and r["y"] is not None]
    original = json.loads((WINTER / "manifest.json").read_text())["rows"]
    original_scans = {r["scan"] for r in original if r["weighted"] and r["supported"]}
    intersection = [r for r in supported if r["scan"] in original_scans]
    if len(intersection) != len(original_scans):
        raise ValueError("Prior supported weighted sample lost origins")
    for key in MODELS:
        score = np.average([(r[key]-r["y"])**2 for r in intersection], weights=[r["weight"] for r in intersection])
        expected = winter["metrics"]["scores"][key[2:] if key!="p_challenger" else "challenger"]["brier"]
        if abs(score-expected) > 1e-9:
            raise ValueError(f"Prior weighted {key} score changed: {score} vs {expected}")
    print(f"Verified {len(comparisons)} February rows (max difference {max(comparisons)}), "
          f"{len(intersection)} earlier winter forecasts", flush=True)
    temp = WORK / "predictions.part.gz"
    with gzip.open(temp,"wt",newline="") as output:
        writer = csv.DictWriter(output,COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(HERE/"predictions.csv.gz")


def main():
    lock_file = RESEARCH / "12-departure/lock.json"
    if sha256(lock_file.read_bytes()).hexdigest() != LOCK_SHA256:
        raise ValueError("Frozen departure model changed")
    lock = json.loads(lock_file.read_text())
    original_manifest = json.loads((WINTER/"manifest.json").read_text())
    gauge = WINTER/"cache/gauge"
    for name,digest in original_manifest["gauge_sha256"].items():
        if sha256((gauge/name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Gauge files differ: {name}")
    obs = load_minutes(cache=gauge)
    WORK.mkdir(exist_ok=True)
    paths = [CACHE/"days"/(str(date(2025,1,5)+timedelta(days=d)).replace("-","")+".json") for d in range(56)]
    waiting = set(paths)
    with ProcessPoolExecutor(4,initializer=limited_threads) as pool:
        while waiting:
            ready = sorted(p for p in waiting if p.exists())
            if not ready:
                time.sleep(3)
                continue
            for path in ready:
                daily(path, obs, lock, pool)
                waiting.remove(path)
    finalize(paths)


if __name__ == "__main__":
    main()
