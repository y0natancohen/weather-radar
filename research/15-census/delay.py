"""Hold radar and target time fixed and replay the frozen models with older coastal gauge readings."""
import csv
from datetime import datetime
import gzip
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "14-dense"))
import storm


def main():
    with gzip.open(HERE/"predictions.csv.gz","rt") as stream:
        inputs = [r for r in csv.DictReader(stream) if r["supported"] == "1"]
    obs = storm.g.load_minutes(cache=HERE.parent/"13-winter/cache/gauge")
    earlier = json.loads((HERE.parent/"12-departure/lock.json").read_text())
    newer = json.loads((HERE.parent/"14-dense/lock.json").read_text())
    end = datetime(2025,3,2,tzinfo=storm.g.ZONE)
    result = {}
    for h, family, params in [(5,earlier["winner"],earlier["models"][earlier["winner"]]),
                              (15,storm.bounded.FAMILY,newer["raw_params"])]:
        rows = []
        for r in inputs:
            t = storm.g.issue_time(r["scan"]) + h*storm.g.MINUTE
            if t in obs and t < end:
                rows.append(dict(scan=r["scan"],horizon=h,w=1,y=int(obs[t]>0),live=float(r[f"live{h}"]),
                                 growth=float(r[f"growth{h}"]),lag5=float(r[f"lag{h}"])))
        base = storm.g.base(rows,"finalist")
        y = np.asarray([r["y"] for r in rows])
        growth = np.mean((base-y)**2)
        levels = {}
        for name, history, delay in [("20",obs,20),("30",obs,30),("40",obs,40),("missing",{},20)]:
            x, available = storm.dep.matrix(rows,history,delay)
            q = storm.dep.forecast(x,rows,params,family)
            p = q if h == 5 else storm.predict(newer["winner"],newer["beta"][str(h)],base,q)
            error = np.mean((p-y)**2)
            levels[name] = dict(brier=float(error),gain_vs_growth=float(1-error/growth),
                                complete_history=int(available.sum()), mean_p=float(p.mean()))
        result[h] = dict(n=len(y),wet=int(y.sum()),growth_brier=float(growth),scenarios=levels)
    (HERE/"delay.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__ == "__main__":
    main()
