"""Test a delayed microwave-calibrated precipitation product as prior rain evidence."""
import argparse
from functools import lru_cache
import json
import numpy as np
import cv2
from PIL import Image
from study import dataset,evaluate,fold_fit,summarize
import study
from fields import sample,LON,LAT,read,HERE,BANK,CENTRAL
from acquire import fetch,LAYERS,CACHE,ThreadPoolExecutor
LAYERS["h60"]=("msg_fes:h60b",60)

def acquire():
    rows=[p.stem for split in ("dev","selection","blind") for p in sorted((BANK/split).glob("*.npz")) if int(p.stem[8:10])%6==0]
    with ThreadPoolExecutor(4) as pool:statuses=list(pool.map(fetch,[(s,"h60") for s in rows]))
    print(sum(statuses),len(rows),flush=True)

if __name__=="__main__":acquire()
