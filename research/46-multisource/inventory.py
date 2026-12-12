"""Record reproducible source coverage for each paired evaluation panel."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from evaluate import groups, masks, HERE


def inventory(file):
    with np.load(file) as src:
        d = dict(src)
    flags = masks(d, groups(d))
    result = {"array_hashes": {k: hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
                              for k,a in d.items()}, "panels":{}}
    for split in np.unique(d["split"]):
        for h in (15,30,60):
            keep = (d["split"]==split)&(d["lead"]==h)
            a = d["active"]&keep
            panel = dict(cases=int(keep.sum()), active=int(a.sum()), active_classes=np.bincount(d["y"][a],minlength=5).tolist())
            def counts(ok):
                wet = a&ok&(d["y"]>0)
                return dict(active=int((a&ok).sum()), wet=int(wet.sum()), storms=len(np.unique(d["storm"][wet])))
            panel["sources"] = {k:counts(v) for k,v in flags.items()}
            panel["complete"] = counts(np.logical_and.reduce([flags[k] for k in ("local","path","donor","wind","humidity","pressure","satstatic","satpath")]))
            result["panels"][f"{split}_{h}"] = panel
    (HERE/"inventory.json").write_text(json.dumps(result,indent=1)+"\n")


if __name__=="__main__":
    inventory(Path(sys.argv[1]))
