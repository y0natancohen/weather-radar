"""Separate forecast motion from motion used to estimate the recent growth residual."""
import json
from unittest.mock import patch
import numpy as np

from case import CACHE,F,HERE,cases,forecast,read

def run():
    model=cases.radar_projector
    rows=[]
    for path in sorted((F/"shadow-verification").glob("*.json")):
        labels=read(path)["labels"]
        if "15" not in labels:continue
        issue=read(F/"shadow"/path.name)
        frames=[cases.image_fields(CACHE/path.stem/(k+".png")) for k in cases.input_stamps(issue["scan"])]
        masks=[r[0] for r in frames];motion=model._flow(masks[-3:])
        residual=model._recent_error(masks)
        import round2_variants
        with patch.object(round2_variants,"_flow",return_value=np.zeros_like(motion)):
            stationary_residual=model._recent_error(masks)
        row=dict(issue=issue["issue"],mm=labels["15"]["mm"],scores={})
        for move,vel in (("moving",motion),("still",np.zeros_like(motion))):
            for error,field in (("moving",residual),("still",stationary_residual)):
                with patch.object(model,"_flow",return_value=vel),patch.object(model,"_recent_error",return_value=field):
                    proj=model.features(frames,[5])
                base=forecast.storm.g.base([dict(horizon=15,growth=float(proj["combined"][0,cases.Y,cases.X]))],"finalist")
                row["scores"][move+"/"+error]=float(base[0])
        if abs(row["scores"]["moving/moving"]-issue["predictions"]["15"]["growth"])>1e-7:
            raise ValueError("Failed to reproduce issued probability")
        rows.append(row)
    metrics={k:float(np.mean([(r["scores"][k]-int(r["mm"]>0))**2 for r in rows])) for k in rows[0]["scores"]}
    (HERE/"motion-components.json").write_text(json.dumps(dict(n=len(rows),brier=metrics,rows=rows),indent=2)+"\n")

if __name__=="__main__":run()
