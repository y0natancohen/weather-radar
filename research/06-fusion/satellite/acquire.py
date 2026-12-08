"""Fetch timestamp-specific EUMETView maps with bounded concurrency."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timedelta,timezone
from io import BytesIO
from pathlib import Path
import subprocess
from urllib.parse import urlencode
from zoneinfo import ZoneInfo

import numpy as np
from PIL import Image

HERE=Path(__file__).resolve().parent
BANK=HERE.parents[1]/"05-sequence/cache"
WEST,SOUTH,EAST,NORTH=33.75,31.55,35.35,32.65
LAYERS={"ir30":("mtg_fd:ir105_hrfi",30),"ir60":("mtg_fd:ir105_hrfi",60),"wv45":("msg_fes:wv062",45),"li30":("mtg_fd:li_afa",30)}
CACHE=HERE/"cache"
def fetch(job):
    stamp,name=job
    t=datetime.strptime(stamp,"%Y%m%d%H%M").replace(tzinfo=ZoneInfo("Asia/Jerusalem")).astimezone(timezone.utc)
    layer,mins=LAYERS[name]
    t-=timedelta(minutes=mins)
    p=CACHE/f"{stamp}-{name}.png"
    if p.is_file(): return True
    args=dict(SERVICE="WMS",VERSION="1.3.0",REQUEST="GetMap",CRS="CRS:84",BBOX=f"{WEST},{SOUTH},{EAST},{NORTH}",WIDTH=160,HEIGHT=112,FORMAT="image/png",STYLES="",TRANSPARENT="TRUE",LAYERS=layer,TIME=t.strftime("%Y-%m-%dT%H:%M:%SZ"))
    url="https://view.eumetsat.int/geoserver/wms?"+urlencode(args)
    res=subprocess.run(["curl","-sS","--max-time","12","-w","%{http_code}",url],capture_output=True)
    body,code=res.stdout[:-3],res.stdout[-3:]
    if code in (b"403",b"429"):raise RuntimeError(f"Request denied HTTP {code}")
    if code!=b"200" or not body.startswith(b"\x89PNG"):
        return False
    with Image.open(BytesIO(body)) as img:
        if img.size!=(160,112):raise ValueError("Incorrect map shape")
        img.verify()
    p.write_bytes(body)
    return True

def jobs():
    for subset in [(0,12),(6,18)]:
        for split in ("dev","selection","blind"):
            rows=[p.stem for p in sorted((BANK/split).glob("*.npz")) if int(p.stem[8:10]) in subset]
            for stamp in rows:
                for name in ("ir30","ir60","wv45"):yield stamp,name
if __name__=="__main__":
    with ThreadPoolExecutor(4) as pool:
        statuses=list(pool.map(fetch,jobs()))
    print(sum(statuses),len(statuses),flush=True)
