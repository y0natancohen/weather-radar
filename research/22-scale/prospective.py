"""Track the frozen one-hour probability adjustment on forecasts made before issue."""
from datetime import datetime
import json
from math import isclose, log
from pathlib import Path
from zoneinfo import ZoneInfo

HERE=Path(__file__).resolve().parent
FIELD=HERE.parent/"16-forward"


def run():
    rows=[]
    for source in sorted((FIELD/"shadow").glob("*.json")):
        issue=json.loads(source.read_text())
        if issue["status"]!="recorded before issue":continue
        q=issue["predictions"].get("60",{})
        if "path_hinge" not in q:continue
        if datetime.fromisoformat(issue["recorded_at"])>=datetime.fromisoformat(issue["issue"]):
            raise ValueError("Forecast recorded too late")
        verified=FIELD/"shadow-verification"/source.name
        label=json.loads(verified.read_text())["labels"].get("60") if verified.exists() else None
        pair=dict(issue=issue["issue"],target=q["target"],path=q["path_peak"],adjusted=q["path_hinge"],
                  changed=not isclose(q["path_peak"],q["path_hinge"],abs_tol=1e-12),mm=None)
        if label is not None:
            if label["target"]!=q["target"]:raise ValueError("Target mismatch")
            pair["mm"]=label["mm"]
            for key in ("path_peak","path_hinge"):
                if not isclose(label["brier"][key],(q[key]-int(pair["mm"]>0))**2,abs_tol=1e-12):
                    raise ValueError("Brier verification mismatch")
        rows.append(pair)
    known=[r for r in rows if r["mm"] is not None]
    changed=[r for r in known if r["changed"]]
    def summary(group):
        scores={}
        if group:
            for k in ("path","adjusted"):
                scores[k]=dict(brier=sum((r[k]-int(r["mm"]>0))**2 for r in group)/len(group),
                               nll=-sum(log(r[k] if r["mm"]>0 else 1-r[k]) for r in group)/len(group))
        return dict(paired=len(group),wet=sum(r["mm"]>0 for r in group),scores=scores)
    out=dict(as_of=datetime.now(ZoneInfo("Asia/Jerusalem")).isoformat(),issued=len(rows),pending=len(rows)-len(known),
             changed_at_issue=sum(r["changed"] for r in rows),verified=summary(known),changed_verified=summary(changed),rows=rows)
    (HERE/"prospective.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")

if __name__=="__main__":run()
