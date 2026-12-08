"""Verify issued coastal forecasts against exact minutes from authenticated station payloads."""
from datetime import UTC, datetime, timedelta
import fcntl
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
import tempfile

from shadow import BASE, HERE, MIN, STANDARD, retrieve


def read_evidence(body, receipt, evidence):
    if not receipt["ok"] or sha256(body).hexdigest() != receipt["sha256"]:
        raise ValueError("Gauge payload differs from its receipt")
    available = datetime.fromisoformat(receipt["receipt"])
    if available.tzinfo is None or datetime.fromisoformat(receipt["request"]) > available:
        raise ValueError("Invalid gauge receipt time")
    for row in json.loads(body)["data"]["records"]:
        stamp = datetime.fromisoformat(row["orig_winter_date"])
        if row["sid"]!="299" or stamp.second or stamp.microsecond or stamp.utcoffset() not in (timedelta(hours=2),timedelta(hours=3)):
            raise ValueError("Invalid coastal gauge record")
        # IMS encodes winter wall time throughout daylight saving time.
        when = stamp.replace(tzinfo=STANDARD).astimezone(UTC)
        mm = row["Rain_1_min"]
        if mm is None:
            continue
        if type(mm) not in (int,float) or not math.isfinite(mm) or mm<0 or when>available:
            raise ValueError(f"Invalid gauge amount or publication time at {when}")
        if when in evidence:
            prev, earlier = evidence[when]
            if prev!=mm:
                raise ValueError(f"Conflicting gauge readings at {when}")
            if datetime.fromisoformat(earlier["receipt"])<=available:
                continue
        evidence[when] = (mm, receipt)


def known_evidence(root):
    evidence = {}
    for path in sorted((root/"shadow").glob("*.json")):
        issue = json.loads(path.read_bytes())
        receipt = issue["receipts"].get("gauge")
        if receipt and receipt["ok"]:
            read_evidence((root/"cache/shadow"/path.stem/"gauge.json").read_bytes(),receipt,evidence)
    for path in sorted((root/"cache/verification").glob("*.json.gz")):
        with gzip.open(path, "rb") as stream:
            packet = json.load(stream)
        read_evidence(packet["body"].encode(),packet["receipt"],evidence)
    return evidence


def archive_verification(folder, body, receipt):
    folder.mkdir(parents=True,exist_ok=True)
    name = datetime.fromisoformat(receipt["receipt"]).astimezone(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    dest = folder/f"{name}-{receipt['sha256']}.json.gz"
    packet = json.dumps(dict(receipt=receipt, body=body.decode()),ensure_ascii=False).encode()
    with tempfile.NamedTemporaryFile(dir=folder,delete=False) as f:
        pending=Path(f.name)
        try:
            f.write(gzip.compress(packet,mtime=0))
            f.flush()
            pending.replace(dest)
        finally:
            pending.unlink(missing_ok=True)


def probabilities(h, pred):
    if h not in ("5","10","15","30","60"):
        raise ValueError(f"Unknown forecast horizon +{h}")
    required = {"growth","live","challenger"} if h in ("5","15") else {"growth","live"}
    allowed = required | {"30":{"neighborhood","scale_decay"},"60":{"path_peak","path_hinge"}}.get(h,set())
    names = pred.keys()-{"target"}
    if not required<=names<=allowed or not all(type(pred[k]) in (int,float) and math.isfinite(pred[k]) and 0<=pred[k]<=1 for k in names):
        raise ValueError(f"Unexpected issued forecast probabilities for +{h}")
    return {name:pred[name] for name in names}


def verify_issue(path, dest, now, fetch, evidence=None, archive=None):
    if evidence is None:
        evidence = {}
    with path.open() as stream:
        fcntl.flock(stream,fcntl.LOCK_EX)
        record = json.load(stream)
        if record["status"] != "recorded before issue":
            return
        issue = datetime.fromisoformat(record["issue"])
        if datetime.fromisoformat(record["recorded_at"]) >= issue:
            raise ValueError(f"Forecast recorded after issue {path}")
        result = json.loads(dest.read_text()) if dest.exists() else dict(issue=record["issue"],labels={})
        if result["issue"]!=record["issue"] or result["labels"].keys()-record["predictions"].keys():
            raise ValueError(f"Verification differs from issued horizons {path}")
        due = {}
        for h,pred in record["predictions"].items():
            target=datetime.fromisoformat(pred["target"])
            if target!=issue+int(h)*MIN:
                raise ValueError(f"Unexpected target for +{h}: {target}")
            p=probabilities(h,pred)
            if h in result["labels"]:
                prior=result["labels"][h]
                mm=prior["mm"]
                if (prior["target"]!=pred["target"] or type(mm) not in (int,float) or not math.isfinite(mm) or mm<0
                        or prior["brier"]!={k:(v-int(mm>0))**2 for k,v in p.items()}
                        or target in evidence and evidence[target][0]!=mm):
                    raise ValueError(f"Conflicting existing verification at {path} +{h}")
            elif target<=now:
                due[h]=target
        missing=[t for t in due.values() if t not in evidence or datetime.fromisoformat(evidence[t][1]["receipt"])>now]
        obtained={}
        if missing and fetch is not None:
            tag=f"{(min(missing)-MIN).astimezone(STANDARD):%Y%m%d%H%M}-{(max(missing)+MIN).astimezone(STANDARD):%Y%m%d%H%M}"
            with tempfile.TemporaryDirectory() as tmp:
                body_path=Path(tmp)/"gauge.json"
                request_started=datetime.now(UTC)
                receipt=fetch(f"{BASE}/en/envista_station_data_time_range/299/Rain_1_min/{tag.replace('-', '/')}/1/W/C/M/W",body_path)
                if receipt["ok"]:
                    body=body_path.read_bytes()
                    if archive is None and "receipt" not in receipt:
                        receipt=dict(receipt,request=request_started.isoformat(),receipt=datetime.now(UTC).isoformat(),sha256=sha256(body).hexdigest())
                    read_evidence(body,receipt,obtained)
                    read_evidence(body,receipt,evidence)
                    if archive is not None:
                        archive_verification(archive,body,receipt)
        added=[]
        for h,target in due.items():
            if target in obtained:
                mm,receipt=obtained[target]
            elif target in evidence and datetime.fromisoformat(evidence[target][1]["receipt"])<=now:
                mm,receipt=evidence[target]
            else:
                continue
            pred=record["predictions"][h]
            result["labels"][h]=dict(target=pred["target"],mm=mm,receipt=receipt,brier={
                model:(p-int(mm>0))**2 for model,p in probabilities(h,pred).items()})
            result["receipt"]=receipt
            added.append(h)
        if added:
            dest.parent.mkdir(exist_ok=True)
            pending=dest.with_suffix(".part")
            pending.write_text(json.dumps(result,indent=2)+"\n")
            pending.replace(dest)
            print(dest,sorted(added))
        if fetch is not None and len(added)<len(due):
            print(path.name,"exact station minutes pending")


def verify():
    evidence=known_evidence(HERE)
    paths=sorted((HERE/"shadow").glob("*.json"))
    for fetch in (retrieve,None):
        # A later request can supply a minute missing during an earlier issue's check.
        for path in paths:
            verify_issue(path,HERE/"shadow-verification"/path.name,datetime.now(UTC),fetch,evidence,HERE/"cache/verification")


if __name__=="__main__":
    verify()
