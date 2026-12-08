"""Resolve the radar sequence surrounding the verified 03:45 station increment."""
from datetime import datetime, timedelta
from hashlib import sha256
import json
from pathlib import Path
import sys
import subprocess

HERE=Path(__file__).resolve().parent
R=HERE.parent
sys.path.insert(0,str(R/"17-texture"))
import cases

def main():
    issue_file=R/"16-forward/shadow/20261208T0115Z.json"
    issue=json.loads(issue_file.read_text())
    verify=json.loads((R/"16-forward/shadow-verification"/issue_file.name).read_text())["labels"]["30"]
    target=datetime.fromisoformat(verify["target"])
    stamp=datetime.strptime(issue["scan"],"%Y%m%d%H%M").replace(tzinfo=cases.ZONE)
    cache=HERE/"work/case"
    cache.mkdir(parents=True,exist_ok=True)
    captures=R/"16-forward/cache/shadow"
    obs={}
    for record in (R/"16-forward/shadow").glob("*.json"):
        rec=json.loads(record.read_text())
        receipt=rec["receipts"].get("gauge")
        file=captures/record.stem/"gauge.json"
        if receipt and receipt["ok"] and file.exists():
            if sha256(file.read_bytes()).hexdigest()!=receipt["sha256"]:raise ValueError("Gauge digest mismatch")
            for r in json.loads(file.read_bytes())["data"]["records"]:
                if r["sid"]!="299":raise ValueError("Wrong gauge")
                mm=r["Rain_1_min"]
                if mm is not None:
                    when=datetime.fromisoformat(r["orig_winter_date"])
                    if when in obs and obs[when]!=mm:raise ValueError("Conflicting observation")
                    obs[when]=mm
    if obs[target]!=verify["mm"]: raise ValueError("Ground truth differs")
    frames=[]
    for step in range(0,9):
        t=stamp+timedelta(minutes=5*step)
        key=t.strftime("%Y%m%d%H%M"); file=cache/(key+".png")
        matches=sorted(captures.glob("*/"+key+".png"))
        if matches:
            file=next((p for p in matches if p.read_bytes().startswith(b"\x89PNG")),file)
        if not file.exists():
            cp=subprocess.run(["curl","-sSL","--retry","1","--max-time","20","-o",str(file),"-w","%{http_code}",
                 f"https://ims.gov.il/sites/default/files/ims_data/map_images/IMSRadar4GIS/IMSRadar4GIS_{key}_0.png"],text=True,capture_output=True)
            if cp.returncode or cp.stdout!="200":
                file.unlink(missing_ok=True); frames.append(dict(stamp=key,http=cp.stdout));continue
        try:
            mask,rank=cases.image_fields(file)
        except cases.UnsupportedFrame as err:
            frames.append(dict(stamp=key,unsupported=str(err)));continue
        frames.append(dict(stamp=key,station_rank=int(rank[cases.CY,cases.CX]),fraction_3km=float(mask[cases.DIST<=3].mean()),
              nearest=cases.nearest(mask>0),gauge_mm=obs.get(t),digest=sha256(file.read_bytes()).hexdigest()))
    p=issue["predictions"]["30"]
    out=dict(issue=issue["issue"],target=target.isoformat(),mm=verify["mm"],growth=p["growth"],live=p["live"],
          frames=frames,measured_wet={t.isoformat():v for t,v in sorted(obs.items()) if stamp<=t<=target and v>0})
    (HERE/"live-case.json").write_text(json.dumps(out,indent=2)+"\n")

if __name__=="__main__":
    main()
