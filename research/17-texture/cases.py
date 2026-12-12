"""Retrospective radar/gauge alignment at the coastal station, with issue inputs explicitly separated."""
import csv
from datetime import datetime, timedelta
import gzip
import json
from math import cos, degrees, radians
from pathlib import Path
import sys
from zoneinfo import ZoneInfo
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
FORWARD = RESEARCH / "16-forward"
sys.path.insert(0, str(RESEARCH / "07-point"))
from predictors import X, Y, features, input_stamps
import features as radar_projector
from observations import load_minutes
from models import GRID, UnsupportedFrame, image_fields
from rain import EAST, WEST, NORTH, SOUTH, mercator

ZONE = ZoneInfo("Asia/Jerusalem")
MINUTE = timedelta(minutes=1)
LAT = 32.058
KM_X = (EAST-WEST)*111.195*cos(radians(LAT))/940
KM_Y = degrees(mercator(NORTH)-mercator(SOUTH))*111.195*cos(radians(LAT))/940
CY, CX = GRID[Y], GRID[X]
Y_OFFSET, X_OFFSET = np.indices((int(GRID[0]+GRID[-1]+1),)*2) - np.array([CY,CX])[:,None,None]
DIST = np.hypot(X_OFFSET * KM_X, Y_OFFSET * KM_Y)


def radar(t):
    path = FORWARD/"cache/radar"/(t.strftime("%Y%m%d%H%M")+".png")
    if not path.exists():
        return None
    try:
        return image_fields(path)
    except UnsupportedFrame:
        return None


def nearest(mask):
    if not np.any(mask):
        return None
    idx = np.unravel_index(np.where(mask,DIST,np.inf).argmin(),mask.shape)
    return dict(km=float(DIST[idx]), east_km=float(KM_X*X_OFFSET[idx]),
                north_km=float(-KM_Y*Y_OFFSET[idx]))


def field(t,obs):
    frame = radar(t)
    result = dict(time=t.isoformat(),gauge_mm=obs[t], gauge_preceding_5min_mm=sum(obs[t-i*MINUTE] for i in range(5)))
    if frame is None:
        result["radar"] = None
        return result
    mask,ranks=frame
    result["radar"] = dict(station_rank=int(ranks[CY,CX]),nearest=nearest(mask>0),
                           nearest_rank5=nearest(ranks>=5),fraction_3km=float(mask[DIST<=3].mean()),
                           fraction_8km=float(mask[DIST<=8].mean()),mean_rank_3km=float(ranks[DIST<=3].mean()))
    return result


def issue_fields(row, test_speeds=False):
    stamp = datetime.strptime(row["scan"],"%Y%m%d%H%M").replace(tzinfo=ZONE)
    ins = [radar(datetime.strptime(s,"%Y%m%d%H%M").replace(tzinfo=ZONE)) for s in input_stamps(row["scan"])]
    f = features(ins,[5])
    projected_by_speed = {}
    if test_speeds:
        flow = radar_projector._flow([frame[0] for frame in ins[-3:]])
        for fraction in (0, .5, .75, 1, 1.25):
            with patch.object(radar_projector, "_flow", return_value=flow*fraction):
                alternative = radar_projector.features(ins,[5])
            projected_by_speed[str(fraction)] = float(alternative["combined"][0,Y,X])
        np.testing.assert_allclose(projected_by_speed["1"], f["combined"][0,Y,X])
    return dict(scan=stamp.isoformat(),raw_growth_by_motion_multiplier=projected_by_speed,issue=(stamp+10*MINUTE).isoformat(),
                last_permitted_gauge=(stamp-10*MINUTE).isoformat(),growth=float(row["p_growth15"]),
                challenger=float(row["p_challenger15"]),live=float(row["p_live15"]),
                raw_fields={k: float(f[k][0,Y,X]) for k in
                            ("live","combined","rank","persistence","speed","vx","vy","correction")})


def main():
    obs=load_minutes(cache=FORWARD/"cache/gauge")
    with gzip.open(FORWARD/"predictions.csv.gz","rt") as file:
        rows=[r for r in csv.DictReader(file) if r["eligible15"]=="1" and r["supported"]=="1" and r["y15"]!=""]
    cases={}
    for name,target in (("false_alarm","2026-03-14T15:35:00+02:00"),("miss","2026-01-28T13:40:00+02:00")):
        row=next(r for r in rows if r["target15"]==target)
        t=datetime.fromisoformat(target)
        seq=[field(t+i*MINUTE,obs) for i in range(-45,46,5)]
        local={str(i):obs[t+i*MINUTE] for i in range(-60,61) if obs[t+i*MINUTE]>0}
        cases[name]=dict(target=target,minute_rain_mm=obs[t],nonzero_minutes_relative_to_target=local,
                         issue_features=issue_fields(row, test_speeds=True),sequence=seq)
    grouped={}
    for key,subset in (("20_highest_probability_dry",sorted([r for r in rows if r["y15"]=="0"],key=lambda r:-float(r["p_challenger15"]))[:20]),
                       ("all_wet",[r for r in rows if r["y15"]=="1"])):
        stats=[]
        for r in subset:
            t=datetime.fromisoformat(r["target15"])
            stats.append(dict(target=r["target15"],observed=field(t,obs)["radar"],
                              issue=issue_fields(r)["raw_fields"]))
        valid=[s for s in stats if s["observed"] is not None]
        grouped[key]=dict(count=len(subset),valid_target_radar=len(valid),
                          station_echo=sum(s["observed"]["station_rank"]>0 for s in valid),
                          station_rank_ge5=sum(s["observed"]["station_rank"]>=5 for s in valid),
                          median_station_rank=float(np.median([s["observed"]["station_rank"] for s in valid])),
                          median_fraction_3km=float(np.median([s["observed"]["fraction_3km"] for s in valid])),
                          median_issue_projected_rank=float(np.median([s["issue"]["rank"] for s in stats])),rows=stats)
    (HERE/"cases.json").write_text(json.dumps(dict(km_per_pixel=[KM_X,KM_Y],cases=cases,groups=grouped),indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
