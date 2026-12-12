"""Check two positive-flash context models on the period covered by the imager."""
import json
from pathlib import Path

import numpy as np
from study import dataset,fold_fit,evaluate,summarize
from fields import read,HERE
import study

original=study.dimensions
def dims(row,family):
    flash=read(row["stamp"],"li30")
    if flash is None:return [np.zeros_like(row["score"])]
    # Blank rendered tiles do not establish sensor health; make zero correction there.
    if family=="li_near":
        active=np.nanmax(row["lightning"])>0
    else:
        active=flash.max()>0
    return [np.ones_like(row["score"])*active]
if __name__=="__main__":
    study.dimensions=dims
    output={}
    for minute in (15,30,60):
        dev=dataset("dev",minute);sel=dataset("selection",minute)
        for fam in ("li_near","li_regional"):
            arm=fold_fit(dev,fam)
            ndev=sum(bool(dims(r,fam)[0][0,0]) for r in dev)
            nsel=sum(bool(dims(r,fam)[0][0,0]) for r in sel)
            dd,_,err=evaluate(sel,fam,arm["weights"])
            summary=summarize(dd,"selection")
            output.setdefault(fam,{})[minute]=dict(development=arm,validation=summary,flashes_dev=ndev,flashes_sel=nsel,changed_center=len(err))
    (HERE/"lightning-results.json").write_text(json.dumps(output,indent=2))
    print(output["li_regional"][15])
