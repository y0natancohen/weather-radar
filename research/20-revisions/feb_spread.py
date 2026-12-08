"""Replay the frozen radar spread correction on every supported February verification minute."""
import csv
import gzip
import json
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"18-disagreement"))
import dense
import short

def main():
    path=HERE/"work/feb-cache/predictions.csv.gz"
    with gzip.open(path,"rt") as stream:
        raw=[r for r in csv.DictReader(stream) if r["supported"]=="1"]
    rows=[dict(scan=r["scan"],horizon=15,w=1,live=float(r["live15"]),growth=float(r["growth15"]),
               lag5=float(r["lag15"]),y=int(r["wet"])) for r in raw]
    growth,live,features=dense.inputs(rows)
    np.testing.assert_allclose(growth,[float(r["growth"]) for r in raw],atol=1e-9)
    np.testing.assert_allclose(live,[float(r["live"]) for r in raw],atol=1e-9)
    lock=json.loads((HERE.parent/"18-disagreement/dense-lock.json").read_text())
    p=dense.predict(lock["family"],features[lock["family"]],growth,lock["coefficients"])
    obs=dense.G.load_minutes(HERE.parent/"07-point/cache/gauge")
    supported=np.ones(len(rows),dtype=bool)
    summary=dense.G.evaluate(rows,dict(growth=growth,live=live,challenger=p),supported,obs)
    old=set(json.loads((HERE.parent/"07-point/february-supported.json").read_text()))
    new=np.array([r["scan"] not in old for r in rows])
    y=np.array([r["y"] for r in rows])
    summary["outside_original_panel"]=dict(n=int(new.sum()),wet=int(y[new].sum()),
        growth_brier=float(np.mean((growth[new]-y[new])**2)),challenger_brier=float(np.mean((p[new]-y[new])**2)))
    (HERE/"feb-spread.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    if "growth5" in raw[0]:
        spec=json.loads((HERE/"short-lock.json").read_text())["5"]["winner"]
        if spec["offset"]!=5: raise ValueError("Expected ten-minute-older forecast")
        by_time={dense.G.issue_time(r["scan"]):q for r,q in zip(raw,growth,strict=True)}
        rows5=[dict(scan=r["scan"],horizon=5,w=1,live=float(r["live5"]),growth=float(r["growth5"]),
                    y=int(obs[dense.G.issue_time(r["scan"])+5*dense.G.MINUTE]>0)) for r in raw]
        fresh=dense.G.base(rows5,"finalist")
        prior=np.array([by_time.get(dense.G.issue_time(r["scan"])-10*dense.G.MINUTE,f) for r,f in zip(raw,fresh,strict=True)])
        pred=short.apply(spec["arm"],fresh,prior-fresh,spec["weights"])
        m=dense.G.evaluate(rows5,dict(growth=fresh,live=dense.G.base(rows5,"reference"),challenger=pred),supported,obs)
        (HERE/"feb-short.json").write_text(json.dumps(m,indent=2,allow_nan=False)+"\n")
    print(len(rows),summary["gain_vs_growth"],summary["outside_original_panel"])

if __name__=="__main__":
    main()
