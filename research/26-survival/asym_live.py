"""Record a locked upward-only radar timing correction on a real pre-issue receipt."""
from datetime import UTC, datetime
from hashlib import sha256
import json
import math
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"25-onset"))
import phase_live as phase
import asymmetry as model
sys.path.insert(0,str(model.HERE.parent/"23-persistence"))
from backup_shadow import store_once

LOCK_HASH = "bffeca6beb3c630c221f9b22301c59f300278b53f25d0d0ce12a6eb3e4540b6f"


def capture(stamp):
    lock = (model.HERE/"asymmetry-lock.json").read_bytes()
    if sha256(lock).hexdigest() != LOCK_HASH:
        raise ValueError("Unexpected model lock")
    m = json.loads(lock)
    path = phase.HERE/f"phase-live-{stamp}.json"
    source = path.read_bytes()
    receipt = json.loads(source)
    issue = datetime.fromisoformat(receipt["issue"])
    if receipt["status"] != "recorded before issue" or datetime.fromisoformat(receipt["recorded_at"]) >= issue:
        raise ValueError("Phase source unavailable by issue")
    base_issue = (phase.shadow.HERE/"shadow"/(stamp+".json")).read_bytes()
    if sha256(base_issue).hexdigest() != receipt["source_sha256"] or receipt["model_sha256"] != phase.LOCK_HASH:
        raise ValueError("Unexpected upstream radar or phase lock")
    upstream = json.loads(base_issue)
    if upstream["issue"] != receipt["issue"] or upstream["predictions"]["15"]["target"] != receipt["target"]:
        raise ValueError("Radar and phase target times differ")
    raw = receipt["prediction"]
    fields = raw["projected"]
    sign = raw["sign"]
    row = dict(horizon=15, growth=fields["25"], directed=fields[{-1:"20",0:"25",1:"35"}[sign]],
               sign=sign, conf=raw["confidence"])
    p = float(model.predict([row],m["winner"],m["weights"])[0])
    base = float(model.ph.g.base([row],"finalist")[0])
    shifted = float(model.ph.g.base([dict(row,growth=row["directed"])],"finalist")[0])
    expected = base + m["weights"][0]*max(0.,shifted-base)*(.5 if sign>0 else 1)
    if not math.isclose(base,raw["growth"],abs_tol=1e-12,rel_tol=0) or not math.isclose(p,expected,abs_tol=1e-12,rel_tol=0):
        raise ValueError("Live and model equations differ")
    out = dict(issue=receipt["issue"],target=receipt["target"],source=str(path.relative_to(model.HERE.parent)),
               phase_receipt_sha256=sha256(source).hexdigest(),lock_sha256=LOCK_HASH,
               growth=base,live=receipt["live"],phase=raw["corrected"],rises_only=p)
    dest = model.HERE/f"asym-live-{stamp}.json"
    if dest.exists():
        existing = json.loads(dest.read_text())
    else:
        try:
            store_once(dest,dict(out),issue)
        except FileExistsError:
            existing = json.loads(dest.read_text())
        else:
            existing = json.loads(dest.read_text())
    saved_at = datetime.fromisoformat(existing.pop("recorded_at"))
    if existing != out or saved_at >= issue:
        raise ValueError("Conflicting or late stored forecast")
    print(dest,existing["rises_only"])



def verify():
    from verify_shadow import known_evidence
    evidence = known_evidence(phase.shadow.HERE)
    verified = []
    for source in sorted(model.HERE.glob("asym-live-????????T????Z.json")):
        r = json.loads(source.read_text())
        base = model.HERE.parent/r["source"]
        if sha256(base.read_bytes()).hexdigest() != r["phase_receipt_sha256"]:
            raise ValueError("Changed issue source")
        if datetime.fromisoformat(r["recorded_at"]) >= datetime.fromisoformat(r["issue"]):
            raise ValueError("Cannot score a late issue")
        target = datetime.fromisoformat(r["target"])
        row = dict(issue=r["issue"],target=r["target"],changed=r["growth"]!=r["rises_only"])
        if target in evidence:
            mm,receipt=evidence[target]
            row.update(mm=mm,gauge_receipt=receipt,brier={key:(r[key]-int(mm>0))**2 for key in ("rises_only","phase","growth","live")})
        verified.append(row)
    (model.HERE/"asym-live-verification.json").write_text(json.dumps(verified,indent=2)+"\n")


if __name__=="__main__":
    if sys.argv[1:]==["--verify-only"]:
        verify()
        sys.exit(0)
    if sys.argv[1:]:
        stamp = sys.argv[1]
    else:
        start = datetime.now(UTC)
        t = start.replace(second=0, microsecond=0)+(5-start.minute%5)*phase.shadow.MIN
        stamp=t.strftime("%Y%m%dT%H%MZ")
        phase.run(None,False)
    capture(stamp)
