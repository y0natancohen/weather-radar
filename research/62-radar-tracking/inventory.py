"""Build a private content-addressed scan index, independent of rain labels."""
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
from concurrent.futures import ProcessPoolExecutor
from io import BytesIO

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research.models import image_fields, UnsupportedFrame

OUT = ROOT / '.radar-week/62'
TZ = ZoneInfo('Asia/Jerusalem')
BLOCKS = dict(engineering=('20240101','20250101'), development=('20250101','20260101'),
              selection=('20260101','20260301'), confirmation=('20260301','20261126'))

def minute(key):
    d = datetime.strptime(key, '%Y%m%d%H%M').replace(tzinfo=TZ)
    if d.replace(fold=0).utcoffset() != d.replace(fold=1).utcoffset() or d.minute % 5:
        return None
    return int(d.timestamp()//60)

def digest(data):
    return hashlib.sha256(data).hexdigest()

def scan(item):
    key, path = item
    t = minute(key)
    if t is None:
        return key, dict(error='clock')
    data = Path(path).read_bytes()
    sha = digest(data)
    try:
        mask, rank = image_fields(BytesIO(data))
    except (UnsupportedFrame, OSError) as exc:
        return key, dict(error=type(exc).__name__, sha=sha)
    file = OUT/'decoded'/f'{sha}.bin'
    if not file.exists():
        import os
        tmp = file.with_suffix(f'.{os.getpid()}.tmp')
        tmp.write_bytes(rank.astype(np.uint8).tobytes())
        tmp.replace(file)
    inner = mask[99:229,99:229]
    active = bool(inner.sum() >= 9 and np.any(cv2.connectedComponentsWithStats(inner)[2][1:,4] >= 9))
    return key, dict(t=t, sha=sha, active=active, area=int(inner.sum()))

if __name__ == '__main__':
    (OUT/'decoded').mkdir(exist_ok=True)
    items = sorted(json.loads((OUT/'manifest.json').read_text()).items())
    with ProcessPoolExecutor(max_workers=8) as pool:
        results = dict(pool.map(scan, items, chunksize=128))
    (OUT/'index.json').write_text(json.dumps(results))
