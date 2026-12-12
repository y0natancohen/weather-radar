"""Clock-sampled Meteosat-12 IR for gauge experiments; the WMS pixel values are styled brightness."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from functools import lru_cache
from io import BytesIO
from pathlib import Path
import re
import subprocess
import sys
from urllib.parse import urlencode
from zoneinfo import ZoneInfo

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
LEGACY = ROOT / "research/06-fusion/satellite/cache"
CACHE = ROOT / ".radar-week/46-satellite/verified"
FIRST = int(datetime(2024, 9, 23, tzinfo=UTC).timestamp())
WIDTH, HEIGHT = 160, 112
WEST, SOUTH, EAST, NORTH = 33.75, 31.55, 35.35, 32.65
LON, LAT = 34.7588, 32.058
ZONE = ZoneInfo("Asia/Jerusalem")
STATIC = ("static_ir", "static_trend")
MOVING = ("moving_ir", "moving_trend")
QUALITY = ("ir_age", "ir_coverage")
ROOT_RADAR = (31.7662931774178858, 37.864813247553009, 29.4468656950938161, 34.5318966003582659)
DEG_X = (ROOT_RADAR[1] - ROOT_RADAR[0]) / 940
MERC = np.arcsinh(np.tan(np.deg2rad(ROOT_RADAR[2:])))
DEG_Y = np.rad2deg((MERC[1]-MERC[0])*np.cos(np.deg2rad(LAT))/940)


def legacy_paths():
    paths = {}
    for name, age in (("ir30", 30), ("ir60", 60)):
        for path in LEGACY.glob(f"*-{name}.png"):
            t = datetime.strptime(path.name.split("-")[0], "%Y%m%d%H%M").replace(tzinfo=ZONE)
            if t.utcoffset() != t.replace(fold=1).utcoffset():
                continue
            stamp = int(t.timestamp()) - 60 * age
            if stamp >= FIRST and stamp % 600 == 0:
                paths[stamp] = path
    return paths


def paths():
    return {int(p.stem): p for p in CACHE.glob("*.png")}


def request(stamp):
    at = datetime.fromtimestamp(stamp, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    query = dict(SERVICE="WMS", VERSION="1.3.0", REQUEST="GetMap", CRS="CRS:84",
                 BBOX=f"{WEST},{SOUTH},{EAST},{NORTH}", WIDTH=WIDTH, HEIGHT=HEIGHT,
                 FORMAT="image/png", STYLES="", TRANSPARENT="TRUE",
                 LAYERS="mtg_fd:ir105_hrfi", TIME=at)
    url = "https://view.eumetsat.int/geoserver/wms?"+urlencode(query)
    res = subprocess.run(["curl", "-sS", "--max-time", "12", "-D", "-", "-w", "%{http_code}", url], capture_output=True)
    header, _, payload = res.stdout.partition(b"\r\n\r\n")
    while payload.startswith(b"HTTP/"):
        header, _, payload = payload.partition(b"\r\n\r\n")
    body, code = payload[:-3], payload[-3:]
    return header, body, code


def fetch(stamp):
    header, body, code = request(stamp)
    if code in (b"429", b"403"):
        raise RuntimeError(f"Service requested acquisition stop: HTTP {code.decode()}")
    if code != b"200":
        return "http_"+code.decode(errors="replace") if code else "transport_error"
    if not body.startswith(b"\x89PNG"):
        return "non_png"
    warning = re.search(rb"Nearest value used: time=([\d\-:.TZ]+) ISO8601", header, re.I)
    if not warning or int(datetime.fromisoformat(warning.group(1).decode()).timestamp()) != stamp:
        return "unverified_time"
    target = CACHE/f"{stamp}.png"
    target.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(BytesIO(body)) as im:
        if im.size != (WIDTH, HEIGHT):
            raise ValueError(f"Unexpected IR image dimensions for {stamp}")
        im.verify()
    tmp = target.with_suffix(".part")
    tmp.write_bytes(body)
    tmp.replace(target)
    return "ok"


def eligible_scans(issues, hours):
    stamps = np.unique(np.asarray(issues, dtype=np.int64) // 1800 * 1800 - 1800)
    stamps = stamps[(stamps >= FIRST+1800) & (((stamps + 1800) // 1800) % (2*hours) == 0)]
    return set(stamps) | set(stamps - 1800)


def eligible_archived_pairs(issues):
    # Earlier archives contain PNGs without the WMS nearest-time receipt. Re-request
    # their overlapping timestamps so every experiment verifies the actual scan.
    old = legacy_paths()
    requested = set(np.asarray(issues)//1800*1800-1800)
    old_pairs = [s for s in requested if s in old and s-1800 in old]
    return set(old_pairs) | {s-1800 for s in old_pairs}


def acquire(jobs):
    from collections import Counter
    jobs = sorted(jobs)
    verified = paths()
    jobs = [int(s) for s in jobs if s not in verified]
    # Interleave dates so a service interruption does not remove an entire split.
    np.random.default_rng(46).shuffle(jobs)
    CACHE.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    print("New IR frames requested", len(jobs), flush=True)
    with ThreadPoolExecutor(4) as pool:
        for start in range(0, len(jobs), 16):
            counts.update(pool.map(fetch, jobs[start:start+16]))
            if (start//16) % 10 == 0:
                print(sum(counts.values()), dict(counts), flush=True)
    print("Finished", dict(counts), flush=True)


@lru_cache(maxsize=128)
def image(path):
    with Image.open(path) as im:
        a = np.asarray(im.convert("RGBA"))
    return np.where(a[:,:,3] == 255, a[:,:,0] / 255., np.nan)


def sample(a, lon, lat):
    valid_xy = np.isfinite(lon) & np.isfinite(lat)
    x = np.rint((np.where(valid_xy, lon, LON)-WEST)*WIDTH/(EAST-WEST)-.5).astype(int)
    y = np.rint((NORTH-np.where(valid_xy, lat, LAT))*HEIGHT/(NORTH-SOUTH)-.5).astype(int)
    inside = valid_xy & (x>=1) & (x<WIDTH-1) & (y>=1) & (y<HEIGHT-1)
    values = np.full((9, x.size), np.nan)
    for i, (dx,dy) in enumerate((i,j) for i in (-1,0,1) for j in (-1,0,1)):
        values[i,inside] = a[y[inside]+dy,x[inside]+dx]
    n = np.isfinite(values).sum(0)
    return np.divide(np.nansum(values,axis=0), n, out=np.full(n.shape,np.nan), where=n>=5), n/9


def features(issue_epoch_seconds, *, lead_minutes=30, vx=None, vy=None, delay_minutes=30):
    issues = np.asarray(issue_epoch_seconds, dtype=np.int64)
    if issues.ndim != 1 or np.any(issues < 1_000_000_000):
        raise ValueError("Issues must be a vector of epoch seconds")
    if delay_minutes < 30:
        raise ValueError("Satellite delay must be at least 30 minutes")
    leads = np.broadcast_to(np.asarray(lead_minutes), issues.shape)
    vx, vy = (np.full(issues.shape, np.nan) if arr is None else np.broadcast_to(arr, issues.shape) for arr in (vx,vy))
    result = {key: np.full(len(issues), np.nan) for key in (*STATIC, *MOVING, *QUALITY)}
    lookup = paths()
    # Reuse each half-hour scan for strictly less than 30 minutes beyond the specified receipt lag.
    stamp = ((issues-delay_minutes*60)//1800)*1800
    for s in np.unique(stamp):
        if s not in lookup or s-1800 not in lookup:
            continue
        rows = np.flatnonzero(stamp == s)
        age = (issues[rows]-s)/60
        cur, old = image(lookup[s]), image(lookup[s-1800])
        at, ca = sample(cur, np.array([LON]), np.array([LAT]))
        past, cb = sample(old, np.array([LON]), np.array([LAT]))
        result["static_ir"][rows], result["static_trend"][rows] = at[0], at[0]-past[0]
        result["ir_coverage"][rows] = min(ca[0], cb[0])
        result["ir_age"][rows] = age
        for value, lag in ((cur, 0), (old, 30)):
            steps = (age+lag+leads[rows])/5
            ir, _ = sample(value, LON-steps*vx[rows]*DEG_X, LAT+steps*vy[rows]*DEG_Y)
            if lag == 0:
                result["moving_ir"][rows] = ir
            else:
                result["moving_trend"][rows] = result["moving_ir"][rows]-ir
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--hours", type=int, choices=(1,2,3,6,12), default=6)
    parser.add_argument("--heldout-hours", type=int, choices=(1,2,3,6,12), default=1)
    args = parser.parse_args()
    for d in ["42-centered","43-peak"]:
        sys.path.insert(0, str(ROOT/"research"/d))
    import trials
    from ground_truth import OFFSETS, labels
    dataset = trials.data(labels, OFFSETS)
    issues = np.unique(np.concatenate([(d["t"]-h)*60 for split in dataset.values() for h,d in split.items()]))
    later = np.unique(np.concatenate([(d["t"]-h)*60 for name,split in dataset.items() if name!="train" for h,d in split.items()]))
    acquire(eligible_scans(issues, args.hours) | eligible_archived_pairs(issues) | eligible_scans(later, args.heldout_hours))
