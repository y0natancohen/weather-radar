"""Score live upward-only timing forecasts against each measured target minute."""
from datetime import datetime, timedelta
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
FIELD = HERE.parent / "16-forward"
sys.path.insert(0, str(FIELD))
from verify_shadow import known_evidence


def main():
    obs = known_evidence(FIELD)
    rows = []
    for path in sorted(HERE.glob("asym-live-????????T????Z.json")):
        r = json.loads(path.read_bytes())
        t = datetime.fromisoformat(r["target"])
        issue = datetime.fromisoformat(r["issue"])
        if t - issue != timedelta(minutes=15) or datetime.fromisoformat(r["recorded_at"]) >= issue:
            raise ValueError("Invalid forecast time")
        if sha256((HERE.parent / r["source"]).read_bytes()).hexdigest() != r["phase_receipt_sha256"]:
            raise ValueError("Changed source forecast")
        row = dict(issue=r["issue"], target=r["target"], changed=abs(r["rises_only"]-r["growth"])>1e-12)
        if t in obs:
            mm, receipt = obs[t]
            row.update(mm=mm, sha256=receipt["sha256"], brier={
                k:(r[k]-int(mm>0))**2 for k in ("growth","live","phase","rises_only")
            })
        rows.append(row)
    dest=HERE/"asym-verification.json"
    dest.write_text(json.dumps(dict(issued=len(rows),verified=sum("mm" in r for r in rows),rows=rows),indent=2)+"\n")

if __name__=="__main__":
    main()
