"""Test whether a fixed or recently observed translation improves rain alerts."""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from models import CENTRAL, GX, GY, UnsupportedFrame, image_fields
from prepare import LEADS, origins, path, stamps
import round2_variants as variants
from study import HOME

OUT = Path(__file__).parent / "03-displacement"
INC = "lk:2:0.35"
SHIFTS = sorted(((x, y) for x in range(-2, 3) for y in range(-2, 3)),
                key=lambda pair: (sum(v*v for v in pair), pair))
WIDTH = CENTRAL.shape[0]
HOME_REGION = np.zeros_like(CENTRAL)
HOME_REGION[HOME] = True
REGIONS = (CENTRAL, ~CENTRAL, HOME_REGION)


def shifted(field, shift):
    dx, dy = shift
    return field[2-dy:2-dy+WIDTH, 2-dx:2-dx+WIDTH]


def tally(field, truth):
    hits = field & truth
    union = field | truth
    return np.array([[np.count_nonzero(a & zone) for a in (hits, union, truth)] for zone in REGIONS])


def forecasts(past, leads):
    yield from variants.fields(past, [INC], leads)


def score(t):
    files = [path(s) for s in stamps(t)]
    if not all(p.exists() for p in files):
        return None
    try:
        frames = [image_fields(p) for p in files]
    except UnsupportedFrame:
        return None
    present = frames[3][0][GY, GX].astype(bool)
    last = next(forecasts(frames[:3], (1,)))[3]
    alignment = []
    for shift in SHIFTS:
        p = shifted(last, shift)
        alignment.append(np.count_nonzero(p & present) / max(1, np.count_nonzero(p | present)))
    recent = int(np.argmax(alignment))
    out = np.empty((len(LEADS), len(SHIFTS)+1, 3, 3), dtype=np.int64)
    misses = np.zeros((len(LEADS), 3, 2), dtype=np.int64)
    for i, (_, lead, _, pred) in enumerate(forecasts(frames[:4], LEADS)):
        assert lead == LEADS[i]
        wet = frames[4+i][0][GY, GX].astype(bool)
        for s, shift in enumerate(SHIFTS):
            out[i,s] = tally(shifted(pred, shift), wet)
        out[i,-1] = out[i,recent]
        missed = wet & ~shifted(pred, (0,0))
        nearby = shifted(cv2.distanceTransform((~pred).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE) <= 2.001, (0,0))
        for j, mask in enumerate(REGIONS):
            misses[i,j] = [np.sum(nearby & missed & mask), np.sum(missed & mask)]
    return t.date().isoformat(), out, misses


def prepare_worker():
    cv2.setNumThreads(1)
    # Extra real forecast pixels ensure shifted forecasts still cover the exact 66×66 scoring area.
    variants.GRID = np.arange(GX[0,0]-2, GX[0,-1]+3)


def run(split):
    daily = {}
    misses = np.zeros((len(LEADS), 3, 2), dtype=np.int64)
    valid = 0
    with ProcessPoolExecutor(3, initializer=prepare_worker) as pool:
        for record in pool.map(score, origins(split), chunksize=4):
            if record is None:
                continue
            day, stats, near = record
            if day not in daily:
                daily[day] = np.zeros_like(stats)
            daily[day] += stats
            misses += near
            valid += 1
    total = sum(daily.values())
    bankfile = ["02-development-footprint.json", "03-selection.json"][split]
    bank = json.loads((OUT.parent/"01-results"/bankfile).read_text())
    expected = np.array(bank["arms"][INC]["days"]).sum(axis=0)[:,:,:3]
    np.testing.assert_array_equal(total[:,0], expected)
    return total, daily, misses, valid


def scores(stats):
    return np.divide(stats[...,0], stats[...,1], where=stats[...,1]>0,
                     out=np.zeros_like(stats[...,0], dtype=np.float64))


def row(stats):
    c, o, h = scores(stats)
    return {"weighted":0.6*c + 0.4*o, "central":c,"outer":o,"home":h,
            "counts":stats.tolist()}


def main():
    dev, _, _, count = run(0)
    csi = scores(dev[:,:-1])
    best = np.argmax(.6*csi[:,:,0]+.4*csi[:,:,1], axis=1)
    frozen = dict(dev_origins=count, per_lead_xy=[SHIFTS[s] for s in best])
    lock = OUT/"locked.json"
    if lock.exists() and json.loads(lock.read_text()) != json.loads(json.dumps(frozen)):
        raise ValueError("Development selection changed")
    lock.write_text(json.dumps(frozen,indent=2))
    val, days, misses, valid = run(1)
    results = {"valid":valid, "leads":{}, "regions":["central","outer","home"],
               "count_fields":["hits","union","observed_wet"],"near_fields":["within_2px","all_misses"]}
    for i, lead in enumerate(LEADS):
        results["leads"][lead*5] = dict(shift=SHIFTS[best[i]], dev_base=row(dev[i,0]), dev_fixed=row(dev[i,best[i]]),
            base=row(val[i,0]), fixed=row(val[i,best[i]]), recent=row(val[i,-1]), near=misses[i].tolist())
    days = {"counts":{day:{name:a[np.arange(5),idx].tolist() for name,idx in (("base",0),("fixed",best),("recent",-1))} for day,a in days.items()}}
    (OUT/"heldout.json").write_text(json.dumps(results,indent=2))
    (OUT/"daily.json").write_text(json.dumps(days))
    print(json.dumps(results["leads"][15]))


if __name__ == "__main__":
    main()
