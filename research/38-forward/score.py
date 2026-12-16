"""Score immutable, paired +15-minute forecasts against the coastal minute gauge."""
import argparse
from collections import defaultdict
from datetime import datetime, timedelta
import json
from pathlib import Path
import sqlite3
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "32-maximum"))
import run as archive
from rolling import dry_control
import live_gauge
from rain_target import TARGET, OFFSETS

START = archive.midnight("2026-12-09")
STOP = archive.midnight("2027-03-01")
DB = Path.home() / "Library/Application Support/WeatherRadar/forward.sqlite3"
MODELS = ("champion", "challenger")


def boundary_end(gauge, latest):
    """Exclude the remainder of an episode already in progress, or possibly in progress."""
    last_wet = None
    last_unknown = None
    for minute in range(START - 360, START):
        mm = gauge.get(minute)
        if mm is None:
            last_unknown = minute
        elif mm > 0:
            last_wet = minute
    if last_wet is None and last_unknown is None:
        return START - 1, True
    latest_possible = max(m for m in (last_wet, last_unknown) if m is not None)
    for minute in range(START, latest + 1):
        if minute - latest_possible > 360:
            return latest_possible, True
        mm = gauge.get(minute)
        if mm is None or mm > 0:
            latest_possible = minute
    return (latest_possible, True) if latest - latest_possible >= 360 else (latest, False)


def storm_membership(gauge):
    previous_minute = last_tip = event = None
    result = {}
    for minute, mm in sorted(gauge.items()):
        if previous_minute is None or minute != previous_minute + 1:
            last_tip = None
        if mm > 0:
            if last_tip is None or minute - last_tip > 360:
                event = minute
            result[minute] = event
            last_tip = minute
        previous_minute = minute
    return result


def dry_calendar_days(gauge):
    days = defaultdict(list)
    for minute, mm in gauge.items():
        day = datetime.fromtimestamp(minute * 60, archive.LOCAL).date()
        days[day].append(mm)
    return {d for d, v in days.items()
            if len(v) == archive.midnight(str(d + timedelta(days=1))) - archive.midnight(str(d))
            and max(v) == 0}


def metrics(rows, storms, days):
    if not rows:
        return {"count": 0}
    t = np.array([row["target"] for row in rows])
    y = np.array([row["label"] for row in rows])
    active = np.array([bool(row["active"]) for row in rows])
    w = np.array([1 if c else 64 if dry_control(m) else 0 for c, m in zip(y,t,strict=True)])
    probs = [np.array([json.loads(row[k]) for row in rows]) for k in MODELS]
    errors = np.column_stack([archive.ranked_errors(p,y).mean(axis=1) for p in probs])
    def means(values, weights):
        if weights.sum() == 0:
            return None
        return dict(zip(MODELS, np.average(values, axis=0, weights=weights).tolist(), strict=True))
    wet = y > 0
    site_days = [datetime.fromtimestamp(int(stamp)*60, archive.LOCAL).date() for stamp in t]
    dry_days = np.array([d in days for d in site_days])
    dates = set(d for d in site_days if d in days)
    rain = np.column_stack([1-p[:,0] for p in probs])
    event_ids = np.array([storms[int(tt)] if c else -1 for tt,c in zip(t,y,strict=True)])
    event_summary = []
    for eid in np.unique(event_ids[active & wet]):
        chosen = active & (event_ids==eid)
        event_summary.append({"first_gauge_tip": datetime.fromtimestamp(int(eid)*60, archive.LOCAL).isoformat(),
                              "active_wet_targets": int(chosen.sum()), "wet_rps": means(errors,chosen)})
    weeks = np.array([(d-datetime.fromtimestamp(START*60,archive.LOCAL).date()).days//7 for d in site_days])
    weeks -= weeks.min()
    weekly = np.stack([np.bincount(weeks, weights=w*active*errors[:,i]) for i in range(2)], axis=1)
    ci = None
    if len(np.unique(weeks[active & wet]))>=2 and np.any(weekly[:,0]>0):
        rng = np.random.default_rng(3301)
        draws = weekly[rng.integers(len(weekly),size=(5000,len(weekly)))].sum(axis=1)
        valid = draws[:,0]>0
        ci = np.quantile(100*(1-draws[valid,1]/draws[valid,0]),[.025,.975]).tolist()
    pair = active & ((y==1)|(y==2))
    pair_score = None
    if np.any(pair):
        low_probs = [p[pair,1:3] for p in probs]
        if all(np.all(low.sum(axis=1)>0) for low in low_probs):
            pair_score = {k:float(np.mean((v[:,0]/v.sum(axis=1)-(y[pair]==1))**2))
                          for k,v in zip(MODELS,low_probs,strict=True)}
    return {"count":len(rows), "active_count":int(active.sum()), "wet_count":int(wet.sum()),
            "active_wet_count":int((active & wet).sum()), "quiet_wet_count":int((~active & wet).sum()),
            "active_design_dry_controls":int(np.sum(active & ~wet & (w>0))),
            "active_rps":means(errors,w*active), "active_all_grid_rps":means(errors,active),
            "active_wet_rps":means(errors,active & wet), "active_dry_rps":means(errors,w*active*~wet),
            "active_dry_rain_probability":means(rain,w*active*~wet),
            "active_conditional_very_light_light_brier":pair_score,
            "all_weather_rps":means(errors,w), "all_grid_rps":means(errors,np.ones(len(rows))),
            "observed_fully_dry_days_with_forecasts":len(dates), "fully_dry_day_forecasts":int(dry_days.sum()),
            "fully_dry_day_mean_rain_probability":means(rain,dry_days),
            "fully_dry_day_10pct_alert_fraction":means((rain>=.10).astype(float),dry_days),
            "active_rps_gain_percent_paired_7day_interval":ci, "storms":event_summary}


def report(db, now, interim=False):
    db.row_factory = sqlite3.Row
    end = min(int(now//60), STOP+12)
    gauge = dict(db.execute("SELECT minute, mm FROM gauge WHERE minute BETWEEN ? AND ?", (START-360,end)))
    excluded_end, resolved = boundary_end(gauge,end)
    tips = storm_membership(gauge)
    storms = {m-k: event for m, event in tips.items() for k in OFFSETS if (m-k)%5 == 0}
    dry_days = dry_calendar_days(gauge)
    scheduled = max(0, min(STOP-5,int(now//300)*5)-START+5)//5
    closed = now >= (STOP+12)*60
    out = {"target_id":TARGET, "period":"2026-12-09 through 2027-02-28 Asia/Jerusalem (issue times)",
           "stage":"closed" if closed else "collecting" if now>=START*60 else "warmup",
           "metrics":"final-window" if closed else "provisional" if interim else "withheld until close",
           "boundary_resolved": resolved, "sites":{}}
    for site in ("coast","home"):
        warm = db.execute("SELECT COUNT(*),COUNT(o.label) FROM forecasts f LEFT JOIN outcomes o USING(target) WHERE site=? AND slot<?",(site,START)).fetchone()
        rows = db.execute("SELECT f.slot,f.target,f.issued,f.active,f.champion,f.challenger,o.label,o.matched FROM forecasts f LEFT JOIN outcomes o USING(target) WHERE f.site=? AND f.slot>=? AND f.slot<? ORDER BY f.slot",
                          (site,START,min(STOP,int(now//60)+1))).fetchall()
        for row in rows:
            if row["target"]!=row["slot"]+15 or row["slot"]%5 or not row["slot"]*60 <= row["issued"] < (row["slot"]+1)*60:
                raise ValueError("Forecast receipt violates the prospective clock")
            if row["label"] is not None and (row["matched"] < (row["target"]+2)*60 or row["label"] not in range(5)):
                raise ValueError("Invalid prospective gauge match")
        # Historical ledgers stored an exact-minute class. Recompute from immutable readings.
        verified = []
        for r in rows:
            if r["matched"] is not None and r["matched"] <= now:
                label = live_gauge.label(gauge, r["target"])
                if label is not None:
                    verified.append(dict(r, label=label))
        scored = [r for r in verified if r["target"]-2>excluded_end]
        for row in scored:
            if row["label"]>0 and row["target"] not in storms:
                raise ValueError("Wet outcome has no supporting gauge tip")
        gauge_expected = max(0,end-(START-360)+1)
        status = {"target":"coast gauge" if site=="coast" else "home radar forecast verified against coast gauge proxy",
                  "scheduled": scheduled, "logged":len(rows), "forecast_coverage":len(rows)/scheduled if scheduled else None,
                  "matched":len(verified), "awaiting_or_missing_gauge":len(rows)-len(verified),
                  "warmup_logged":int(warm[0]),"warmup_matched":int(warm[1]),
                  "outside_boundary_episode":len(scored), "boundary_excluded":len(verified)-len(scored),
                  "missing_gauge_minutes_including_boundary_history":gauge_expected-len(gauge)}
        if closed or interim:
            status["scores"] = metrics(scored,storms,dry_days)
            available_wet = {target for target in range(START+15, START+15+5*scheduled, 5)
                             if target-2>excluded_end and target in storms
                             and all(minute in gauge for minute in range(target-2,target+3))}
            status["verified_wet_grid_targets"] = len(available_wet)
            status["verified_wet_grid_without_forecast"] = len(available_wet-{r["target"] for r in rows})
        if closed:
            status["review_status"] = ("inconclusive: incomplete gauge or boundary coverage"
                                       if gauge_expected!=len(gauge) or not resolved or len(rows)!=len(verified)
                                       else "inconclusive: insufficient storm weeks"
                                       if status["scores"].get("active_rps_gain_percent_paired_7day_interval") is None
                                       else "eligible for explicit user review only")
        out["sites"][site] = status
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DB)
    parser.add_argument("--interim",action="store_true",help="Show exploratory model scores before the forward window closes")
    args = parser.parse_args()
    with sqlite3.connect(args.db.expanduser().resolve().as_uri()+"?mode=ro",uri=True) as db:
        db.execute("BEGIN")
        print(json.dumps(report(db,time.time(),args.interim), indent=2, allow_nan=False))


if __name__=="__main__":
    main()
