"""Four observed IMS frames and the two locked +15-minute ordinal forecasts."""
import hashlib
import io
import json
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from functools import lru_cache
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE.parent/"37-transitions"), str(HERE.parent/"05-sequence"), str(ROOT)]
import compare
from features import features
from models import CENTER, HALF_SCORE, cv2, image_fields, pixel
from rain import fetch

LOCK_PATH = HERE.parent/"37-transitions/lock.json"
LOCK_SHA = "0fbc6d6c50e21653ce794fc0c343eea628391c99464d0a0480b7b2c30753465c"
LOCAL = ZoneInfo("Asia/Jerusalem")
COAST = (32.0580,34.7588)


class RadarUnavailable(RuntimeError):
    """An expected IMS input is absent, malformed, or ambiguously timestamped."""


def frame_schedule(slot):
    if slot.tzinfo is None or slot.utcoffset() is None:
        raise ValueError("Expected timezone-aware issue slot")
    slot = slot.astimezone(UTC)
    if slot.minute % 5 or slot.second or slot.microsecond:
        raise ValueError("Expected a five-minute clock boundary")
    pairs = []
    for age in (25,20,15,10):
        stamp = slot-timedelta(minutes=age)
        local = stamp.astimezone(LOCAL)
        if local.replace(fold=0).utcoffset() != local.replace(fold=1).utcoffset():
            raise RadarUnavailable("The IMS local frame identifier is ambiguous during the clock change")
        path = "/sites/default/files/ims_data/map_images/IMSRadar4GIS/IMSRadar4GIS_" + local.strftime("%Y%m%d%H%M") + "_0.png"
        pairs.append((stamp,path))
    return pairs


@lru_cache(maxsize=8)
def load_frame(stamp,path):
    requested = datetime.now(UTC)
    try:
        payload = fetch(path)
    except (subprocess.CalledProcessError, OSError) as exc:
        raise RadarUnavailable(f"Could not fetch {path}: {exc}") from exc
    received = datetime.now(UTC)
    fields = decode_frame(io.BytesIO(payload), path)
    return fields, dict(scan_utc=stamp.isoformat(),path=path,sha256=hashlib.sha256(payload).hexdigest(),
                        requested_at=requested.isoformat(),received_at=received.isoformat())


def decode_frame(source, name):
    try:
        return image_fields(source)
    except (ValueError, OSError, IndexError, SyntaxError, Image.DecompressionBombError) as exc:
        raise RadarUnavailable(f"Invalid IMS radar for {name}: {exc}") from exc


def cached_frames(store, slot):
    schedule = frame_schedule(slot)
    stamps = [int(stamp.timestamp()) for stamp, _ in schedule]
    try:
        tiles = store.radar_tiles(stamps, int(slot.timestamp()))
    except (FileNotFoundError, ValueError) as exc:
        raise RadarUnavailable(f"Missing cached IMS radar: {exc}") from exc
    frames = [decode_frame(path, path) for path, _ in tiles]
    manifest = [{"observed": stamp, "sha256": digest}
                for stamp, (_, digest) in zip(stamps, tiles, strict=True)]
    return frames, manifest


def radar_values(frames, sites):
    xy = {}
    for name,(lat,lon) in sites.items():
        col,row = pixel(lat,lon)
        x,y = col-CENTER[0]+HALF_SCORE,row-CENTER[1]+HALF_SCORE
        if not (2<=x<2*HALF_SCORE-2 and 2<=y<2*HALF_SCORE-2):
            raise ValueError(f"Forecast neighborhood outside the evaluated radar grid at {name}")
        xy[name] = x,y
    if not any(mask.any() for mask,_ in frames[-2:]):
        return {name:[0.,0.,0.] for name in xy}
    # The lock uses +15 from issue and exactly 10 minutes from final scan to issue.
    cv2.setNumThreads(1)
    data = features(frames,(5,))
    combined,live = data["combined"][0],data["live"][0]
    return {name:[float(combined[y,x]),float(live[y,x]),float(combined[y-2:y+3,x-2:x+3].max())]
            for name,(x,y) in xy.items()}


def predict(slot, gauge_features, *, location_file=None):
    schedule = frame_schedule(slot)
    raw = LOCK_PATH.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=LOCK_SHA:
        raise ValueError("The forward-test model lock changed")
    lock = json.loads(raw)
    home = json.loads((Path(location_file) if location_file else ROOT/".location.json").read_text())
    sites = {"home":(home["latitude"],home["longitude"]), "coast":COAST}
    gauge = np.asarray(gauge_features,dtype=float)
    if (gauge.shape!=(4,) or not np.isfinite(gauge).all() or np.any(gauge<0)
            or gauge[0]>gauge[1] or gauge[3] not in (0,1) or gauge[2]>61):
        raise ValueError("Invalid delayed gauge features")
    loaded = [load_frame(stamp,path) for stamp,path in schedule]
    values = radar_values([frame for frame,_ in loaded],sites)
    x = np.array([values[name]+gauge.tolist() for name in sites])
    q = compare.study.prior.growth_probability(x[:,0],lock["growth_coefficients"])
    base,delta = compare.active_eval.trials.templates(x,q,np.array(lock["wet_shares"]),"occurrence")
    active,models = compare.forecasts(x,base,delta,np.array(lock["coefficients"]))
    selected = models[lock["selected"]]
    for p in (base,selected):
        if not (np.isfinite(p).all() and (p>=0).all() and np.allclose(p.sum(1),1)):
            raise ValueError("Invalid frozen forecast distribution")
    return dict(sites={name:dict(active=bool(active[i]),champion=base[i].tolist(),challenger=selected[i].tolist(),
                                 features=x[i].tolist()) for i,name in enumerate(sites)},
                radar=[receipt for _,receipt in loaded],lock_sha256=LOCK_SHA)
