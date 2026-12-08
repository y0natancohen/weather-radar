"""Count the consequences of applying the frozen one-hour probabilities at fixed alert thresholds."""
import json
import numpy as np
import hinge
from recalibrate import HERE, read

def run():
    parts=[read(k) for k in ("january","february","march")]
    _,y,_,p,_=[np.concatenate(v) for v in zip(*parts,strict=True)]
    model=json.loads((HERE/"hinge-lock.json").read_text())
    q=hinge.forecast(p,model["family"],model["coefficients"])
    order=np.argsort(p)
    if (np.diff(q[order])<-1e-12).any():
        raise ValueError("Correction changed ranking")
    out={}
    for threshold in (.05,.1,.2,.3,.5):
        out[str(threshold)]={}
        for name,values in (("trajectory",p),("adjusted",q)):
            alert=values>=threshold
            out[str(threshold)][name]=dict(wet_hits=int(y[alert].sum()),dry_alerts=int((1-y[alert]).sum()),missed_wet=int(y[~alert].sum()))
    (HERE/"alerts.json").write_text(json.dumps(out,indent=2)+"\n")

if __name__=="__main__":run()
