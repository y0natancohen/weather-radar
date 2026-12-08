"""Causal four-scan features and independent single-frame echo verification at radar pixels."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
from PIL import Image, UnidentifiedImageError

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent/"32-maximum"), str(HERE.parents[1])]
import radar
from research.models import HALF_INPUT, LEGEND

LEADS = (15, 30, 60)
STEPS = tuple((10+h)//5 for h in LEADS)
station_pixel = radar.p.pixel


@lru_cache(maxsize=1)
def archive():
    # The same inventory excludes conflicting arrays, including conflicting duplicate exports.
    images, _, _ = radar.inventory()
    return images


def stamp(epoch):
    t = datetime.fromtimestamp(int(epoch)*60, radar.p.TZ)
    if t.replace(fold=0).utcoffset() != t.replace(fold=1).utcoffset():
        return None
    return t.strftime(radar.p.FMT)


def coordinates(sites):
    result = {}
    size = radar.p.HALF_SCORE
    for name,(lat,lon) in sites.items():
        x,y = station_pixel(lat,lon)
        cx,cy = radar.p.CENTER
        if not (2 <= x-cx+size < 2*size-2 and 2 <= y-cy+size < 2*size-2):
            # Preserve the established production field near Tel Aviv; center
            # an equal-size input field on external gauges instead of clipping.
            cx,cy = x,y
        if not (HALF_INPUT <= cx <= 940-HALF_INPUT and HALF_INPUT <= cy <= 940-HALF_INPUT):
            raise ValueError(f"{name} cannot supply a full radar context")
        result.setdefault((cx,cy),{})[name] = (x-cx+size,y-cy+size)
    return result


@lru_cache(maxsize=36)
def frame_at(path,center):
    if center == radar.p.CENTER:
        return radar.checked_frame(path)
    try:
        with Image.open(path) as image:
            if (image.size,image.mode,image.info.get("transparency")) != ((940,940),"P",0):
                return None
            x,y = center
            a = np.asarray(image.crop((x-HALF_INPUT,y-HALF_INPUT,x+HALF_INPUT,y+HALF_INPUT)))
            palette = np.asarray(image.getpalette(),dtype=np.float32).reshape(-1,3)
            if np.any(np.ptp(palette[np.unique(a[a!=0])],axis=1)==0):
                return None
            rank = 1 + np.sum((palette[:,None,:]-LEGEND[None,:,:])**2,axis=2).argmin(axis=1)
            rank[0] = 0
            return (a!=0).astype(np.uint8),rank[a].astype(np.float32)
    except (UnidentifiedImageError,OSError) as exc:
        if isinstance(exc,UnidentifiedImageError) or "truncated" in str(exc).lower():
            return None
        raise


def point_fields(job):
    epoch, paths, center, points = job
    frames = [frame_at(path,center) for path in paths]
    if any(frame is None for frame in frames):
        return epoch, center, None
    if not any(mask.any() for mask, _ in frames):
        return epoch, center, [[(0.,)*7]*len(LEADS) for _ in points]
    fields = radar.p.features(frames, STEPS)
    values = []
    for x,y in points:
        rows = []
        for i in range(len(LEADS)):
            growth = fields["combined"][i]
            rows.append(tuple(map(float, (
                growth[y,x], fields["live"][i,y,x], growth[y-2:y+3,x-2:x+3].max(),
                fields["rank"][i,y,x], fields["persistence"][i,y,x],
                fields["vx"][i,y,x], fields["vy"][i,y,x]))))
        values.append(rows)
    return epoch, center, values


def extract(sites, scans):
    """Map site and (UTC scan epoch minute, forecast lead) to seven radar values.

    Output order: growth, live, max5, rank, persistence, vx, vy. Velocities
    are pixels per five minutes, positive east/right and south/down.
    """
    points = coordinates(sites)
    images = archive()
    counts = Counter()
    jobs = []
    for epoch in sorted(set(map(int,scans))):
        names = tuple(stamp(epoch-lag) for lag in (15,10,5,0))
        if not all(name in images for name in names):
            counts["missing_or_ambiguous"] += 1
            continue
        paths = tuple(images[name] for name in names)
        for center, group in points.items():
            jobs.append((epoch,paths,center,tuple(group.values())))
    result = {site:{} for site in sites}
    with ProcessPoolExecutor(max_workers=6, initializer=radar.single_thread) as pool:
        for epoch, center, values in pool.map(point_fields, jobs, chunksize=32):
            if values is None:
                counts["unsupported"] += 1
                continue
            for site,rows in zip(points[center],values,strict=True):
                for h,row in zip(LEADS,rows,strict=True):
                    result[site][epoch,h] = row
            counts["usable"] += 1
    print("Causal radar coverage (requested epochs missing images; supported/unsupported origin-crops)",dict(counts),file=sys.stderr,flush=True)
    return result


def echoes(sites,times):
    """Single observed radar echo by site and UTC epoch minute for verification only."""
    points = coordinates(sites)
    images = archive()
    result = {site:{} for site in sites}
    counts = Counter()
    for epoch in sorted(set(map(int,times))):
        name = stamp(epoch)
        if name not in images:
            counts["missing_or_ambiguous"] += 1
            continue
        for center,group in points.items():
            frame = frame_at(images[name],center)
            if frame is None:
                counts["unsupported"] += 1
                continue
            mask, _ = frame
            offset = mask.shape[0]//2 - radar.p.HALF_SCORE
            for site,(x,y) in group.items():
                result[site][epoch] = int(mask[y+offset,x+offset])
            counts["usable"] += 1
    print("Observed single-scan echo coverage",dict(counts),file=sys.stderr,flush=True)
    return result
