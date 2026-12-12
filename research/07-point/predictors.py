"""Forecast at the Tel Aviv Coast gauge from four archived inputs, without opening target frames."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
from datetime import datetime, timedelta
from functools import lru_cache
import gzip
import json
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
FUSION = RESEARCH / "06-fusion"
SEQUENCE = RESEARCH / "05-sequence"
sys.path[:0] = [str(SEQUENCE), str(FUSION / "joined"), str(RESEARCH)]
from features import features
from loop import predict
from models import CENTRAL, CENTER, HALF_SCORE, UnsupportedFrame, image_fields, pixel
from bank import fields as fusion_fields
from multi_model import environment, read_tables, shifts

TZ = ZoneInfo("Asia/Jerusalem")
FMT = "%Y%m%d%H%M"
STEPS = tuple(range(1, 15))
OUTPUT_LEADS = (10, 15, 20, 25, 35, 40, 65, 70)
RADAR_FOLDERS = (
    RESEARCH/"data", RESEARCH/"cache/round2-blind", SEQUENCE/"archive/cache",
    RESEARCH/"03-coverage/cache", RESEARCH/"04-coverage/fallback/cache",
    FUSION/"confirm/cache", FUSION/"prospective-season/cache",
)
ENRICHED = (FUSION/"surface/cache/enriched", FUSION/"surface/cache/enriched-season")
COLUMNS = ("scan", "scan_lead", "sampling", "live", "growth", "spatial", "max5", "lag5",
           "lag5_spatial", "sequence", "fusion")
CHAIN = json.loads((SEQUENCE/"locked.json").read_text())["chain"]
FROZEN = json.loads((FUSION/"joined/lock.json").read_text())["model"]["research"]
PX, PY = pixel(32.0580,34.7588)
X, Y = PX-CENTER[0]+HALF_SCORE, PY-CENTER[1]+HALF_SCORE


def index_images(folders):
    files = {}
    for folder in folders:
        for path in folder.glob("????????????.png"):
            if path.stem.isdigit():
                files.setdefault(path.stem, path)
    return files


def input_stamps(scan):
    dt = datetime.strptime(scan, FMT)
    times = [dt - timedelta(minutes=i) for i in (15, 10, 5, 0)]
    for t in times:
        if t.replace(tzinfo=TZ,fold=0).utcoffset() != t.replace(tzinfo=TZ,fold=1).utcoffset():
            return ()
    return tuple(t.strftime(FMT) for t in times)


@lru_cache(maxsize=12)
def radar_image(path):
    try:
        return image_fields(path)
    except UnsupportedFrame:
        return None


@lru_cache(maxsize=1)
def tables():
    return read_tables()


def one(job):
    scan, paths, sampling = job
    cv2.setNumThreads(1)
    inputs = [radar_image(path) for path in paths]
    if any(x is None for x in inputs):
        return "unsupported", []
    # All active external shift rules in the frozen model are independent of radar scene descriptors.
    if any(key.startswith("interaction/") for key, _ in FROZEN["rules"]):
        raise ValueError("External model requires scene descriptors")
    env = environment([scan], [[0., 0., 0., 0.]], tables())
    shift = shifts(FROZEN, env, 1)[0]
    dry = not any(np.any(mask) for mask, _ in inputs)
    if not dry:
        data = features(inputs, STEPS)
        data["minutes"] = np.array(STEPS)*5
    rows = []
    for minute in OUTPUT_LEADS:
        offset = 0 if minute <= 10 else int(np.rint(.5*shift)) if minute >= 60 else shift
        if dry:
            rows.append((scan, minute, sampling, 0., 0., 0., 0., 0., 0., 0., np.clip(-.005*offset,0.,1.)))
            continue
        i = minute//5-1
        p = data["combined"][i]
        old = data["combined"][i-1]
        f = {k: vals[i] for k, vals in data.items()}
        sequence = predict(f, CHAIN, minute)
        fused = fusion_fields(data, i, scan)[FROZEN["arch"]]
        score = np.clip(fused[Y,X] - np.float32(.005*offset), 0., 1.)
        rows.append((scan, minute, sampling, data["live"][i,Y,X], p[Y,X], p[Y-1:Y+2,X-1:X+2].mean(),
                     p[Y-2:Y+3,X-2:X+3].max(), old[Y,X], old[Y-1:Y+2,X-1:X+2].mean(), sequence[Y,X], score))
    return "ok", rows


def is_primary(stamp):
    if "20251124" <= stamp[:8] <= "20260215":
        return stamp[-2:] == "00"
    stride = 3 if stamp >= "20261012" else 6
    return stamp[-2:] == "00" and int(stamp[8:10]) % stride == 0


def write_features(manifest, output, workers):
    regular = index_images(RADAR_FOLDERS)
    files = index_images((*RADAR_FOLDERS,*ENRICHED,HERE/"cache/radar"))
    if manifest:
        selected = json.loads(manifest.read_text())
        if not isinstance(selected, list) or not all(isinstance(k,str) and len(k)==12 and k.isdigit() for k in selected):
            raise ValueError("Expected a JSON list of YYYYMMDDHHMM radar timestamps")
    else:
        selected = [s for s in files if any(lo <= s[:8] <= hi for lo,hi in (
            ("20251027","20260118"), ("20260316","20260412"),("20261012","20261122")))]
    jobs, counts = [], Counter()
    for scan in sorted(set(selected)):
        stamps = input_stamps(scan)
        if not stamps:
            counts["dst"] += 1
        elif any(k not in files for k in stamps):
            counts["missing"] += 1
        else:
            sampling = "manifest" if manifest else ("uniform" if is_primary(scan) else "cadence") if all(k in regular for k in stamps) else "enriched"
            jobs.append((scan, [files[k] for k in stamps], sampling))
    temp = output.with_suffix(".partial")
    print(f"{len(jobs)} complete sets of input paths out of {len(set(selected))} requested", flush=True)
    with gzip.open(temp,"wt",newline="") as file, ProcessPoolExecutor(workers) as pool:
        writer = csv.writer(file)
        writer.writerow(COLUMNS)
        for status, rows in pool.map(one,jobs,chunksize=12):
            counts[status] += 1
            writer.writerows(rows)
    temp.replace(output)
    print(output, dict(counts), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--manifest",type=Path)
    parser.add_argument("--output",type=Path,default=HERE/"features.csv.gz")
    parser.add_argument("--workers",type=int,default=4)
    args = parser.parse_args()
    write_features(args.manifest, args.output, args.workers)
