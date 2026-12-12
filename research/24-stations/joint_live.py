"""Record issue-time comparisons of the frozen regional gauge models."""
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
import fcntl
from hashlib import sha256
import json
import math
from pathlib import Path
import sys
import time
import tempfile

import numpy as np
from scipy.special import expit, logit

import climate
from long_receipt import BASE, STANDARD, prediction, retrieve, store_once
from verify_shadow import HERE as FIELD, known_evidence, read_evidence

HERE = Path(__file__).resolve().parent
MIN = climate.j.n.MINUTE
ZONE = climate.j.n.g.ZONE
DEST = HERE / "work/joint-live"
LOCKS = {
    HERE / "joint-lock.json": "de1ddf3486a9f86ff85a9ef4d6e055e587323c5a2828a44f5cc6d33e328216fb",
    HERE / "climate-lock.json": "5755ad43becfad90bb6ee759d3d435c11f6bb55dcc9e4af468d73a4829e59fa0",
    HERE.parent / "23-persistence/elapsed-lock.json": "f79a17536fe206ffd6d3ab063dd77910e04ab567d7274b1b42d49a9352c55c17",
}


def frozen():
    models = []
    for path, expected in LOCKS.items():
        raw = path.read_bytes()
        if sha256(raw).hexdigest() != expected:
            raise ValueError(f"Frozen model differs: {path.name}")
        models.append(json.loads(raw))
    return models


def predict(recent, prior, south, east, direction, speed, models):
    joint, clim, original = models
    if (joint["local"], joint["region"], clim["selected"]) != ("recent_rate", "both", "three_days"):
        raise ValueError("Unexpected frozen configuration")
    if len(recent) != 60 or len(prior) != 4320 or len(south) != 6 or len(east) != 6:
        raise ValueError("Unexpected source window")
    coverage = dict(recent=int(np.isfinite(recent).sum()), prior=int(np.isfinite(prior).sum()),
                    ashdod=int(np.isfinite(south).sum()), bet_dagan=int(np.isfinite(east).sum()),
                    wind=bool(np.isfinite(direction) and np.isfinite(speed)))
    if coverage["recent"] != 60:
        return coverage, {}, {}
    tips = np.flatnonzero(recent > 0)
    gap = int(tips[0]) if len(tips) else 60
    x = np.array([1, int(bool(len(tips))), np.log1p(len(tips)), np.exp(-gap/15)*bool(len(tips))])
    bearing = np.arctan2((climate.j.n.COAST[1] - climate.j.n.BET_DAGAN[1]) *
                         np.cos(np.deg2rad(climate.j.n.COAST[0])), climate.j.n.COAST[0] - climate.j.n.BET_DAGAN[0])
    toward = coverage["wind"] and speed >= 1 and np.cos(np.deg2rad(direction+180)-bearing) > .5
    south_gate = len(tips) == 0 and coverage["ashdod"] == 6 and np.sum(south) > 0
    east_gate = len(tips) == 0 and coverage["bet_dagan"] == 6 and np.sum(east) > 0 and toward
    previous = dict(three_days=(np.array([coverage["prior"]]), np.array([sum(prior > 0)]),
                                np.array([coverage["prior"] >= 4320*.8])))
    adjustment = clim["weight"]*climate.cov(dict(previous=previous), clim["rate"], "three_days")[0]
    local = x @ joint["coef"]
    combined = local + np.array([south_gate, east_gate]) @ joint["rcoef"]
    probabilities = dict(original=float(prediction(np.array([gap]), np.array([len(tips)]), original["50"])[0]),
                         local=float(expit(local)), regional=float(expit(combined)),
                         recent_climate_local=float(expit(local+adjustment)), recent_climate_regional=float(expit(combined+adjustment)))
    fields = dict(recent_wet=len(tips), gap=gap, prior_wet=int(np.sum(prior > 0)), ashdod_gate=bool(south_gate),
                  bet_dagan_gate=bool(east_gate), climate_adjustment=float(adjustment))
    return coverage, fields, probabilities


def number(value, limit=None):
    if value in (None, "-", ""):
        return np.nan
    value = float(value)
    if not math.isfinite(value) or value < 0 or (limit is not None and value > limit):
        raise ValueError("Invalid station reading")
    return value


def window(issue, source, raw, received):
    offset = 35 if source == "coast" else 55
    cutoff = issue-offset*MIN
    count = 4380 if source == "coast" else 6
    step = 1 if source == "coast" else 10
    values = np.full(count, np.nan)
    wind = (np.nan, np.nan)
    seen = set()
    for r in json.loads(raw)["data"]["records"]:
        if source == "coast":
            if r["sid"] != "299":
                raise ValueError("Wrong coast station")
            t = datetime.fromisoformat(r["orig_winter_date"]).replace(tzinfo=STANDARD)
            rain = number(r["Rain_1_min"])
        else:
            sid, name = ("124","Ashdod Port") if source == "ashdod" else ("54","Bet Dagan")
            if r["sid"] != sid or r["sname"] != name:
                raise ValueError("Wrong regional station")
            t = datetime.strptime(r["date_for_sort"], "%Y%m%d%H%M").replace(tzinfo=STANDARD)
            rain = number(r["Rain"])
        if t > received or t.second or t.microsecond:
            raise ValueError("Invalid measurement time")
        age = (cutoff-t)/MIN
        if not 0 <= age < count*step:
            continue
        if age % step or t in seen:
            raise ValueError("Unexpected reporting grid")
        seen.add(t)
        values[int(age)//step] = rain
        if source == "dagan" and age == 0:
            wind = (number(r["WD"],360),number(r["WS"]))
    return values, wind


def source_url(issue, name):
    sid, fields, length, ending = {"coast":("299","Rain_1_min",4379,35),"ashdod":("124","Rain",50,55),
                                  "dagan":("54","Rain&WD&WS",50,55)}[name]
    stop=issue-ending*MIN
    # The regional endpoint forwards hour-aligned bounds; window() enforces the exact cutoff.
    extra_minutes = (-stop.minute) % 60 if name != "coast" else 0
    request_end = stop + (extra_minutes + 1) * MIN
    tag=f"{(stop-length*MIN).astimezone(STANDARD):%Y%m%d%H%M}/{request_end.astimezone(STANDARD):%Y%m%d%H%M}"
    method="envista_station_data_time_range" if name=="coast" else "envista_station_all_data_time_range"
    return f"{BASE}/en/{method}/{sid}/{fields}/{tag}/1/W/C/M/W"


def capture():
    now = datetime.now(UTC)
    delta=(5-now.minute)%10 or 10
    issue=now.replace(second=0,microsecond=0)+delta*MIN
    folder=DEST/issue.strftime("%Y%m%dT%H%MZ")
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/"capture.lock").open("w") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        dest=folder/"issue.json"
        if dest.exists():return
        _capture(issue,folder,dest)


def _capture(issue,folder,dest):
    models=frozen()
    sources=("coast","ashdod","dagan")
    best={};scores={};attempts={k:[] for k in sources}
    todo=list(sources)
    for attempt in range(3):
        if not todo:break
        def request(name):
            body=folder/f"{name}-{attempt+1}.json";url=source_url(issue,name)
            remaining=(issue-datetime.now(UTC)).total_seconds()-3
            if remaining<1:return name,None
            rec=retrieve(url,body,min(18,remaining))
            rec.update(url=url,file=body.name)
            return name,rec
        with ThreadPoolExecutor(3) as pool:
            replies=list(pool.map(request,todo))
        for name,rec in replies:
            if rec is None:continue
            attempts[name].append(rec)
            if not rec["ok"] or datetime.fromisoformat(rec["receipt"])>=issue:continue
            raw=(folder/rec["file"]).read_bytes()
            if sha256(raw).hexdigest()!=rec["sha256"]:raise ValueError("Changed response bytes")
            values,w=window(issue,name,raw,datetime.fromisoformat(rec["receipt"]))
            score=(int(np.isfinite(values[:60]).sum()),int(np.isfinite(values).sum()),int(np.isfinite(w).sum()))
            if name not in scores or score>scores[name]:
                scores[name]=score;best[name]=values,w,rec["file"]
        todo=[s for s in sources if s not in best or (s=="coast" and scores[s][:2]<(60,3516)) or
              (s!="coast" and (scores[s][0]<6 or s=="dagan" and scores[s][2]<2))]
        if todo and attempt<2:
            wait=min(40,max(0,(issue-datetime.now(UTC)).total_seconds()-24))
            if wait<1:break
            time.sleep(wait)
    coast=best["coast"][0] if "coast" in best else np.full(4380,np.nan)
    ash=best["ashdod"][0] if "ashdod" in best else np.full(6,np.nan)
    dag,wind=best["dagan"][:2] if "dagan" in best else (np.full(6,np.nan),(np.nan,np.nan))
    coverage,features,probs=predict(coast[:60],coast[60:],ash,dag,*wind,models)
    result=dict(issue=issue.astimezone(ZONE).isoformat(),target=(issue+15*MIN).astimezone(ZONE).isoformat(),
                coast_cutoff=(issue-35*MIN).isoformat(),regional_cutoff=(issue-55*MIN).isoformat(),coverage=coverage,
                features=features,probabilities=probs,status="issued" if probs else "missing coastal history",
                attempts=attempts,used={k:v[2] for k,v in best.items()},locks={p.name:h for p,h in LOCKS.items()})
    store_once(dest,result,issue)


def report():
    now=datetime.now(UTC)
    observations=known_evidence(FIELD);out=[]
    for ledger in sorted(DEST.glob("*/issue.json")):
        record=json.loads(ledger.read_bytes())
        for receipt in record["attempts"]["coast"]:
            if receipt["ok"]:
                read_evidence((ledger.parent/receipt["file"]).read_bytes(),receipt,observations)
        followup = ledger.parent / "availability.json"
        if followup.exists():
            snapshot = json.loads(followup.read_bytes())
            if snapshot["original_sha256"] != sha256(ledger.read_bytes()).hexdigest():
                raise ValueError("Snapshot issue mismatch")
            receipt = snapshot["receipts"].get("coast")
            if receipt and receipt["ok"]:
                read_evidence((ledger.parent / receipt["file"]).read_bytes(), receipt, observations)
    for f in sorted(DEST.glob("*/issue.json")):
        r=json.loads(f.read_text())
        if datetime.fromisoformat(r["recorded_at"])>=datetime.fromisoformat(r["issue"]):raise ValueError("Late issue")
        for attempts in r["attempts"].values():
            for a in attempts:
                if a["ok"] and sha256((f.parent/a["file"]).read_bytes()).hexdigest()!=a["sha256"]:
                    raise ValueError("Source digest mismatch")
        t=datetime.fromisoformat(r["target"])
        if t != datetime.fromisoformat(r["issue"]) + 15 * MIN:
            raise ValueError("Unexpected gauge forecast target")
        if t in observations and t<=now and r["probabilities"]:
            mm,source=observations[t];r["verified"]=dict(mm=mm,receipt=source,brier={k:(p-int(mm>0))**2 for k,p in r["probabilities"].items()})
        followup=f.parent/"availability.json"
        if followup.exists():
            snapshot=json.loads(followup.read_text())
            if snapshot["original_sha256"]!=sha256(f.read_bytes()).hexdigest():raise ValueError("Snapshot issue mismatch")
            for name,rec in snapshot["receipts"].items():
                if rec["ok"] and sha256((f.parent/rec["file"]).read_bytes()).hexdigest()!=rec["sha256"]:
                    raise ValueError(f"Snapshot digest mismatch: {name}")
            if (snapshot["issue"], snapshot["target"]) != (r["issue"], r["target"]):
                raise ValueError("Snapshot forecast window mismatch")
            if datetime.fromisoformat(snapshot["recorded_at"]) >= datetime.fromisoformat(r["issue"]):
                raise ValueError("Late availability snapshot")
            if t in observations and t <= now and snapshot["conditional_probabilities"]:
                mm, source = observations[t]
                snapshot["verified"] = dict(mm=mm, receipt=source, brier={
                    k: (p - int(mm > 0))**2 for k, p in snapshot["conditional_probabilities"].items()
                })
            r["availability_snapshot"]=snapshot
        out.append(r)
    DEST.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=DEST,mode="w",delete=False) as tmp:
        tmp.write(json.dumps(out,indent=2,allow_nan=False)+"\n")
        name=tmp.name
    Path(name).replace(HERE/"joint-live.json")


def availability():
    now=datetime.now(UTC)
    issue=now.replace(second=0,microsecond=0)+((5-now.minute)%10 or 10)*MIN
    folder=DEST/issue.strftime("%Y%m%dT%H%MZ")
    with (folder / "capture.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _availability(issue, folder)


def _availability(issue, folder):
    original=(folder/"issue.json").read_bytes()
    earlier=json.loads(original)
    if datetime.fromisoformat(earlier["issue"])!=issue:raise ValueError("Issue mismatch")
    dest=folder/"availability.json"
    if dest.exists():return
    def request(source):
        url=source_url(issue,source);body=folder/f"{source}-availability.json"
        budget=(issue-datetime.now(UTC)).total_seconds()-2
        if budget<1:raise ValueError("Snapshot deadline too close")
        r=retrieve(url,body,min(15,budget));r.update(url=url,file=body.name)
        return source,r
    sources = ("coast", "ashdod", "dagan")
    missing = []
    if earlier["coverage"]["recent"] < 60 or earlier["coverage"]["prior"] < 3456:
        missing.append("coast")
    if earlier["coverage"]["ashdod"] < 6:
        missing.append("ashdod")
    if earlier["coverage"]["bet_dagan"] < 6 or not earlier["coverage"]["wind"]:
        missing.append("dagan")
    with ThreadPoolExecutor(3) as pool:
        receipts = dict(pool.map(request, missing))
    readings, used, stamps = {}, {}, {}
    for source in sources:
        candidates = []
        for rec in earlier["attempts"][source]:
            if rec["file"] == earlier["used"].get(source):
                candidates.append(rec)
        if source in receipts and receipts[source]["ok"]:
            candidates.append(receipts[source])
        default_size = 4380 if source == "coast" else 6
        readings[source] = np.full(default_size, np.nan), (np.nan, np.nan)
        best_score = None
        for rec in candidates:
            raw = (folder / rec["file"]).read_bytes()
            received = datetime.fromisoformat(rec["receipt"])
            if sha256(raw).hexdigest() != rec["sha256"] or received >= issue:
                raise ValueError("Late or mismatched availability receipt")
            values, wind = window(issue, source, raw, received)
            score = (np.isfinite(values[:60]).sum(), np.isfinite(values).sum(), np.isfinite(wind).sum())
            if best_score is not None and score <= best_score:
                continue
            best_score = score
            readings[source] = values, wind
            used[source] = rec["file"]
            key = "orig_winter_date" if source == "coast" else "date_for_sort"
            stamps[source] = max((r[key] for r in json.loads(raw)["data"]["records"]), default=None)
    coast = readings["coast"][0]
    coverage,features,probs=predict(coast[:60],coast[60:],readings["ashdod"][0],readings["dagan"][0],*readings["dagan"][1],frozen())
    result=dict(purpose="availability-only snapshot",original_sha256=sha256(original).hexdigest(),issue=earlier["issue"],
                target=earlier["target"],coverage=coverage,features=features,newest_fixed_utc2=stamps,
                conditional_probabilities=probs,original_probabilities=earlier["probabilities"],receipts=receipts,used=used)
    store_once(dest,result,issue)


if __name__=="__main__":
    if sys.argv[1:] not in ([],["--verify-only"],["--availability-only"]):raise ValueError("Unexpected option")
    if not sys.argv[1:]:capture()
    if sys.argv[1:]==["--availability-only"]:availability()
    report()
