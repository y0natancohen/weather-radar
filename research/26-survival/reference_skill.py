"""Put the incremental timing gains on the same scale as skill over a frozen climate prior."""
import json
from datetime import date
from pathlib import Path
import numpy as np
from scipy.special import expit

HERE=Path(__file__).resolve().parent
lock=json.loads((HERE.parent/"07-point/lock.json").read_text())["climatology"]
prior=float(expit(lock["maps"]["10/15"]["beta"][0]))
daily=json.loads((HERE/"timing-audit.json").read_text())["pooled"]["days"]
rng=np.random.default_rng(261)
boot=np.zeros((5000,5))
totals=np.zeros(5)
for year in sorted({r["date"][:4] for r in daily}):
    rows=[r for r in daily if r["date"].startswith(year)]
    first=date.fromisoformat(rows[0]["date"])
    blocks=np.zeros(((date.fromisoformat(rows[-1]["date"])-first).days//2+1,5))
    for r in rows:
        wet,n=r["wet"],r["n"]
        null=wet*(1-prior)**2+(n-wet)*prior**2
        blocks[(date.fromisoformat(r["date"])-first).days//2]+=[null,r["base_sum"],r["base_sum"]-r["gain"],n,wet]
    totals+=blocks.sum(axis=0)
    picks=rng.integers(len(blocks),size=(5000,len(blocks)))
    boot+=blocks[picks].sum(axis=1)
scores={}
for col,key in ((1,"growth"),(2,"phase")):
    scores[key]=dict(brier=totals[col]/totals[3],relative_gain=1-totals[col]/totals[0],
        gain_ci=np.quantile((boot[:,0]-boot[:,col])/boot[:,3],[.025,.975]).tolist(),
        skill_ci=np.quantile(1-boot[:,col]/boot[:,0],[.025,.975]).tolist())
out=dict(prior=prior,n=int(totals[3]),wet=int(totals[4]),climate_brier=totals[0]/totals[3],scores=scores)
(HERE/"reference-skill.json").write_text(json.dumps(out,indent=2)+"\n")
print(out)
