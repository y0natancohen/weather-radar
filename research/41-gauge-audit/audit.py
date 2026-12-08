"""Audit exact-minute gauge labels and replay causal rain-occurrence adjustments."""
import csv
import gzip
import json
import sys
from collections import defaultdict
from datetime import date, datetime, timedelta
from functools import lru_cache
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "serving"), str(ROOT / "research"), str(ROOT)]
from calibration import horizon_models
from champion import predict
from models import CENTER, HALF_INPUT, UnsupportedFrame, image_fields, pixel

LOCAL = ZoneInfo("Asia/Jerusalem")
DAY = date(2026, 12, 6)
MINUTE = timedelta(minutes=1)
SOURCE = ROOT / "research/32-maximum"
RAW = ROOT / "research/07-point/cache/gauge/minute-202611300000-202612070000.json.gz"
PARAMS = horizon_models()


def timestamp(s):
    return datetime.fromisoformat(s).astimezone(LOCAL)


@lru_cache(maxsize=4096)
def rank(scan):
    name = scan.strftime("%Y%m%d%H%M.png")
    for folder in (ROOT / ".radar-week", SOURCE / "backfill-cache"):
        path = folder / name
        if path.exists():
            try:
                _, intensity = image_fields(path)
            except UnsupportedFrame:
                continue
            x, y = pixel(32.0580, 34.7588)
            x, y = x - CENTER[0] + HALF_INPUT, y - CENTER[1] + HALF_INPUT
            return float(np.median(intensity[y-1:y+2, x-1:x+2]))
    return None


def evaluate(rows, horizon):
    y, p, five, bridge, gate, active = np.asarray(rows).T
    q = np.asarray(PARAMS[horizon][1])
    wet = y > 0
    out = dict(n=len(y), wet=int(wet.sum()), active=int(active.sum()), five=int(five.sum()), bridge=int(bridge.sum()),
               boosts=int(gate.sum()), rate=float(p.mean()), wet_mean=float(p[wet].mean()) if wet.any() else None)
    for name, prob in (("baseline", p), ("ongoing", np.where(gate, 2*p/(1+p), p)),
                       ("always90", np.full_like(p, .9))):
        mass = np.column_stack((1-prob, q*prob[:, None]))
        rps = ((mass.cumsum(axis=1)[:, :4] - (y[:, None] <= np.arange(4)))**2).mean(axis=1)
        out[name] = dict(rps=rps.mean(), active_rps=rps[active.astype(bool)].mean(), brier=np.mean((prob-wet)**2),
                         wet_brier=np.mean((1-prob[wet])**2) if wet.any() else None,
                         dry_brier=np.mean(prob[~wet]**2) if (~wet).any() else None)
    return out


if __name__ == "__main__":
    raw = json.load(gzip.open(RAW, "rt"))["data"]["records"]
    gauge = {}
    for r in raw:
        t = timestamp(r["orig_winter_date"])
        assert r["sid"] == "299" and t not in gauge
        gauge[t] = r["Rain_1_min"]
    day = {t: v for t, v in gauge.items() if t.date() == DAY}
    assert len(day) == 1440 and all(isinstance(v, (float,int)) and v >= 0 for v in day.values())
    with gzip.open(SOURCE / "gauge.csv.gz", "rt") as f:
        merged = {timestamp(r["target"]): float(r["mm"]) for r in csv.DictReader(f) if r["target"][:10] in ("2026-12-05","2026-12-06")}
    assert all(merged[t] == v for t, v in day.items())
    wet = {t for t,v in gauge.items() if isinstance(v,(int,float)) and v>0}
    print("day", len(day), round(sum(day.values()),1), len(wet & day.keys()), "min wet",min(day[t] for t in wet & day.keys()),"isolated zero between wet minutes",sum(t-MINUTE in wet and t+MINUTE in wet and v==0 for t,v in day.items()))
    print("wet minutes and mm by hour",[(h,len([t for t in day if t.hour==h and t in wet]),round(sum(v for t,v in day.items() if t.hour==h),1)) for h in range(24)])
    panels = defaultdict(list)
    seen = set()
    with gzip.open(SOURCE / "pairs.csv.gz", "rt") as f:
        for r in csv.DictReader(f):
            if r["scan_age_minutes"] != "10" or r["lead_minutes"] not in ("15","30","60") or r["target_utc"][:10] < "2026-11-29":
                continue
            t = timestamp(r["target_utc"])
            if not date(2026,11,30) <= t.date() <= DAY:
                continue
            h = int(r["lead_minutes"])
            assert (t,h) not in seen
            seen.add((t,h))
            scan = timestamp(r["scan_utc"])
            cutoff = timestamp(r["issue_utc"])-20*MINUTE
            readings = [gauge.get(cutoff-i*MINUTE) for i in range(15)]
            known = all(isinstance(v,(int,float)) for v in readings)
            past = [rank(scan-i*5*MINUTE) for i in range(3)] if known and sum(readings)>=.2 else []
            gate = len(past)==3 and all(v is not None and v>=3 for v in past)
            prob = 1-predict(PARAMS[h],float(r["growth"]))["probabilities"][0]
            y = ["Dry","Very light rain","Light rain","Moderate rain","Heavy rain"].index(r["class"])
            assert (y>0)==(gauge[t]>0)
            five = float(r["centered_five_minute_mm"])>0
            bridge = t in wet or (t-MINUTE in wet and t+MINUTE in wet)
            hour = [gauge.get(cutoff-i*MINUTE) for i in range(60)]
            active = (any(float(r[k])>0 for k in ("growth","live","max5")) or
                      any(not isinstance(v,(float,int)) or v>0 for v in hour))
            panels[(str(DAY) if t.date()==DAY else "preceding six days",h)].append((y,prob,five,bridge,gate,active))
    for (panel,horizon),rows in sorted(panels.items()):
        print(panel,horizon,json.dumps(evaluate(rows, horizon)))
