"""Lock and confirm the winning alert schedule using the independent January archive."""
import hashlib
import json
from datetime import datetime

import numpy as np
from judge import compare, judge, safe
from multiscale import INC, OUT, evaluate
from prepare import ROOT
from study import clean


def main():
    selection = json.loads((OUT/"selection.json").read_text())
    feasible = [name for name, row in selection.items() if name != INC and safe(row["delta"])]
    finalist = max(feasible, key=lambda name: selection[name]["delta"]["gain15"])
    archive = ROOT/"03-coverage"
    manifest_file = archive/"manifest.json"
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    lock = dict(finalist=finalist, manifest_sha256=digest(manifest_file),
                source_sha256=digest(ROOT/"multiscale.py"), selection_sha256=digest(OUT/"selection.json"))
    with (OUT/"locked.json").open("x") as file:
        json.dump(lock,file,indent=2)
    manifest = json.loads(manifest_file.read_text())
    for stamp in manifest["usable"]:
        for key in manifest["origins"][stamp]:
            assert digest(archive/"cache"/(key+".png")) == manifest["frames"][key]["sha256"]
    dates = [datetime.strptime(s,"%Y%m%d%H%M").isoformat() for s in manifest["usable"]]
    test = evaluate("confirmation",[INC,finalist],archive/"cache",dates,datetime(2025,1,5))
    a,b = [test[arm]["days"] for arm in (finalist,INC)]
    wet_days = int(np.count_nonzero(np.array(b)[:,2,0,2]))
    coverage = len(dates)/len(manifest["origins"])
    verdict = judge(selection[finalist]["delta"],[a,b],coverage >= .8 and wet_days >= 4)
    verdict.update(wet_days=wet_days, coverage=coverage, finalist=finalist)
    (OUT/"verdict.json").write_text(json.dumps(clean(verdict),indent=2,allow_nan=False))
    print(verdict)


if __name__ == "__main__":
    main()
