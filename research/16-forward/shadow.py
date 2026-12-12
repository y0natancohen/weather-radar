"""Capture one receipt-timed coastal forecast for the next five-minute issue, independently of the CLI."""
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta, timezone
import fcntl
import gzip
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

import forecast
from models import UnsupportedFrame
from predictors import OUTPUT_LEADS

LONG = forecast.RESEARCH/"21-long"
sys.path.insert(0,str(LONG))
import neighborhood
import path as path_model

SCALE = forecast.RESEARCH/"22-scale"
sys.path.insert(0,str(SCALE))
import hinge
import scale

LONG_LOCKS = {
    SCALE/"scale-lock.json": "95362e0d5771b6b67366194a745053b7b0b5e2854faae21544bd06541031050e",
    SCALE/"hinge-lock.json": "92067d4071cb7c43714875c06e2c736ba99f2a7e9362bb647b9bc5b9c93bc979",
    LONG/"neighborhood-lock.json": "48a7cdcd37cb921bb47010d607a5df56261615e24b6116234390e8f64be03563",
    LONG/"path-lock.json": "3bf8bea29c467ea96779bbd8eeea97a3d8dff6cb620b5cdd7c6da6ac00010e53",
}

HERE = Path(__file__).resolve().parent
LOCAL = ZoneInfo("Asia/Jerusalem")
STANDARD = timezone(timedelta(hours=2))
MIN = timedelta(minutes=1)
BASE = "https://ims.gov.il"


def retrieve(url, path, timeout=20):
    attempt = datetime.now(UTC)
    proc = subprocess.run(["curl","--silent","--show-error","--location","--max-time",str(timeout),
                           "--output",str(path),"--write-out","%{http_code}",url],capture_output=True,text=True)
    received = datetime.now(UTC)
    ok = proc.returncode == 0 and proc.stdout == "200"
    return dict(request=attempt.isoformat(),receipt=received.isoformat(),http=proc.stdout,
                exit_code=proc.returncode,error=proc.stderr.strip(),ok=ok,
                sha256=sha256(path.read_bytes()).hexdigest() if ok else None)


def collect(jobs, issue, *, clock=lambda: datetime.now(UTC), sleep=time.sleep, fetch=retrieve):
    history = {key: [] for key, _, _ in jobs}
    remaining = list(jobs)
    deadline = issue - timedelta(seconds=3)
    with ThreadPoolExecutor(2) as pool:
        def request(url, path):
            budget = (deadline-clock()).total_seconds()
            if budget < 0.1:
                return None
            return fetch(url, path, min(20, budget))
        for attempt in range(4):
            futures = [(job, pool.submit(request,job[1],job[2])) for job in remaining]
            remaining = []
            for job, future in futures:
                receipt = future.result()
                if receipt is None:
                    continue
                key = job[0]
                history[key].append(receipt)
                transient = (receipt["exit_code"] in (5,6,7,16,18,28,35,52,55,56,92)
                             or receipt["http"] in ("404","408")
                             or receipt["http"].startswith("5"))
                if key != "gauge" and transient and not receipt["ok"]:
                    remaining.append(job)
            if not remaining or attempt == 3:
                break
            budget = (deadline-clock()).total_seconds()
            # Space attempts across the remaining publication window and leave time for retrieval.
            if budget < 13:
                break
            sleep(max(10,(budget-3)/(4-attempt)))
    return history


def run():
    start=datetime.now(UTC)
    issue = start.replace(second=0,microsecond=0) + (5-start.minute%5)*MIN
    dest=HERE/"shadow"/issue.strftime("%Y%m%dT%H%MZ.json")
    dest.parent.mkdir(exist_ok=True)
    if dest.exists():
        print(dest.read_text())
        return
    folder=HERE/"cache/shadow"/issue.strftime("%Y%m%dT%H%MZ")
    folder.mkdir(exist_ok=True,parents=True)
    with (folder/"capture.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if dest.exists():
            print(dest.read_text())
            return
        capture(issue,dest,folder)


def point_predictions(issue, scan, paths, obs):
    frames = [forecast.radar_image(path) for path in paths]
    if any(frame is None for frame in frames):
        raise UnsupportedFrame("Unsupported radar in prospective input")
    steps = tuple(range(1,15))
    projected = forecast.features(frames,steps)
    departure = json.loads((forecast.RESEARCH/"12-departure/lock.json").read_text())
    block = json.loads((forecast.RESEARCH/"14-dense/lock.json").read_text())
    neighborhood_fit = json.loads((LONG/"neighborhood-lock.json").read_text())["30"]
    path_fit = json.loads((LONG/"path-lock.json").read_text())["60"]
    hinge_fit = json.loads((SCALE/"hinge-lock.json").read_text())
    scale_fit = json.loads((SCALE/"scale-lock.json").read_text())["30"]
    results = {}
    for horizon in (5,10,15,30,60):
        step = (10+horizon)//5
        y,x = forecast.winter.Y,forecast.winter.X
        rows = [dict(scan=scan,horizon=horizon,live=float(projected["live"][step-1,y,x]),
                     growth=float(projected["combined"][step-1,y,x]),
                     lag5=float(projected["combined"][step-2,y,x]))]
        growth = forecast.storm.g.base(rows,"finalist")
        live = forecast.storm.g.base(rows,"reference")
        pred = dict(target=(issue+horizon*MIN).astimezone(LOCAL).isoformat(),
                    growth=float(growth[0]),live=float(live[0]))
        if horizon==5:
            pred["challenger"] = float(forecast.storm.dep.predict(rows,departure,obs,delay=20)[0])
        if horizon==15:
            xg,_ = forecast.storm.dep.matrix(rows,obs,20)
            q = forecast.storm.dep.forecast(xg,rows,block["raw_params"],forecast.storm.bounded.FAMILY)
            pred["challenger"] = float(forecast.storm.predict(block["winner"],block["beta"]["15"],growth,q)[0])
        if horizon==30:
            current=projected["combined"][step-1]
            previous=projected["combined"][step-2]
            rows[0].update(spatial=float(current[y-1:y+2,x-1:x+2].mean()),
                           max5=float(current[y-2:y+3,x-2:x+3].max()),
                           lag5_spatial=float(previous[y-1:y+2,x-1:x+2].mean()))
            _, _, _, *fields = scale.features(("shadow", scan, paths[-3:], (30,)))[0]
            _, base, changes = scale.predictors(rows, horizon, [fields])
            pred["scale_decay"] = float((base + scale_fit["weight"] * changes[scale_fit["arm"]])[0])
            anchor,design=neighborhood.inputs(rows)
            pred["neighborhood"]=float(neighborhood.pred(anchor,design[neighborhood_fit["arm"]],neighborhood_fit["coeff"])[0])
        if horizon==60:
            # Only the archived lead grid was available to the fitted path model.
            projections={minute:(float(projected["combined"][minute//5-1,y,x]),
                                 float(projected["live"][minute//5-1,y,x])) for minute in OUTPUT_LEADS}
            design=path_model.design([path_model.path_shape(projections,horizon)])
            peak=path_model.forecast(rows,horizon,design[path_fit["winner"]],path_fit["coef"])
            pred["path_peak"]=float(peak[0])
            pred["path_hinge"]=float(hinge.forecast(peak,hinge_fit["family"],hinge_fit["coefficients"])[0])
        results[horizon] = pred
    return results


def capture(issue, dest, folder):
    scan=(issue-10*MIN).astimezone(LOCAL).strftime("%Y%m%d%H%M")
    keys=forecast.winter.input_stamps(scan)
    if len(keys)!=4:
        raise ValueError("Ambiguous radar timestamps")
    end=issue-20*MIN
    gauge_tag=f"{(issue-120*MIN).astimezone(STANDARD):%Y%m%d%H%M}-{end.astimezone(STANDARD):%Y%m%d%H%M}"
    jobs=[(k,f"{BASE}/sites/default/files/ims_data/map_images/IMSRadar4GIS/IMSRadar4GIS_{k}_0.png",folder/(k+".png")) for k in keys]
    jobs.append(("gauge",f"{BASE}/en/envista_station_data_time_range/299/Rain_1_min/{gauge_tag.replace('-','/')}/1/W/C/M/W",folder/"gauge.json"))
    attempts=collect(jobs,issue)
    receipts={key:events[-1] for key,events in attempts.items() if events}
    radar_ready=all(key in receipts and receipts[key]["ok"] for key in keys)
    report=dict(issue=issue.astimezone(LOCAL).isoformat(), scan=scan,
                model_sha256={p.parent.name:v for p,v in forecast.LOCKS.items()},
                receipts=receipts,attempts=attempts)
    report["model_sha256"].update({path.stem:expected for path,expected in LONG_LOCKS.items()})
    for path,expected in (forecast.LOCKS | LONG_LOCKS).items():
        if forecast.digest(path)!=expected:
            raise ValueError("Frozen model changed")
    unsupported = None
    if radar_ready and datetime.now(UTC) < issue:
        try:
            for key in keys:
                forecast.winter.mask(folder/(key+".png"))
        except UnsupportedFrame as error:
            unsupported = str(error)
    if not radar_ready:
        report["status"]="radar unavailable at collection"
    elif unsupported:
        report.update(status="unsupported radar product", reason=unsupported)
    elif datetime.now(UTC)>=issue:
        report["status"]="inputs missed issue deadline"
    else:
        obs={}
        if "gauge" in receipts and receipts["gauge"]["ok"]:
            raw=(folder/"gauge.json").read_bytes()
            records=json.loads(raw)["data"]["records"]
            if records:
                (folder/f"minute-{gauge_tag}.json.gz").write_bytes(gzip.compress(raw,mtime=0))
                obs=forecast.winter.load_minutes(cache=folder)
        by_delay = {delay: all(issue-(delay+i)*MIN in obs for i in range(60))
                    for delay in (20,30,35,45,60)}
        report["gauge_history_complete_by_delay"] = by_delay
        report["complete_gauge_history"] = by_delay[20]
        predictions=point_predictions(issue,scan,tuple(folder/(k+".png") for k in keys),obs)
        report.update(status="recorded before issue", predictions=predictions)
    recorded=datetime.now(UTC)
    if "predictions" in report and recorded>=issue:
        del report["predictions"]
        report["status"]="computation missed issue deadline"
    report["recorded_at"]=recorded.isoformat()
    pending=dest.with_suffix(".part")
    pending.write_text(json.dumps(report,indent=2))
    if "predictions" in report and datetime.now(UTC)>=issue:
        del report["predictions"]
        report.update(status="publication missed issue deadline",recorded_at=datetime.now(UTC).isoformat())
        pending.write_text(json.dumps(report,indent=2))
    pending.replace(dest)
    print(report["issue"],report["status"],dest)


if __name__=="__main__":
    run()
