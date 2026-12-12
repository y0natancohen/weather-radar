"""Measure how concentrated the previously frozen timing improvement is across rainy days."""
from datetime import date
import json
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
R=HERE.parent
sys.path.insert(0,str(R/"25-onset"))
import phase_error as ph


def analyze(rows):
    days=np.array([r[0] for r in rows])
    y,p,q,l=np.array([r[1:] for r in rows]).T
    delta=(p-y)**2-(q-y)**2
    base=(p-y)**2
    result={}
    for key,mask in (("all",np.ones(len(y),bool)),("wet_targets",y==1),("dry_targets",y==0)):
        result[key]=dict(n=int(mask.sum()),gain_sum=float(delta[mask].sum()),brier_growth=float(base[mask].mean()),
                         brier_phase=float(np.mean((q[mask]-y[mask])**2)),brier_live=float(np.mean((l[mask]-y[mask])**2)))
    daily=[]
    for day in sorted(set(days)):
        mask=days==day
        daily.append(dict(date=str(day),wet=int(y[mask].sum()),changed=int((np.abs(p[mask]-q[mask])>.001).sum()),
                          base_sum=float(base[mask].sum()), n=int(mask.sum()),gain=float(delta[mask].sum()),without_day_skill=float(delta[~mask].sum()/base[~mask].sum())))
    rainy=[r for r in daily if r["wet"]]
    rng=np.random.default_rng(26)
    sampled=np.zeros((5000,3))
    for year in sorted({r["date"][:4] for r in daily}):
        group=[r for r in daily if r["date"].startswith(year)]
        origin=date.fromisoformat(group[0]["date"])
        blocks=np.zeros(((date.fromisoformat(group[-1]["date"])-origin).days//2+1,3))
        for r in group:
            blocks[(date.fromisoformat(r["date"])-origin).days//2]+=[r["gain"],r["base_sum"],r["n"]]
        indices=rng.integers(len(blocks),size=(5000,len(blocks)))
        sampled+=blocks[indices].sum(axis=1)
    return dict(skill_ci=np.quantile(sampled[:,0]/sampled[:,1],[.025,.975]).tolist(),
                gain_ci=np.quantile(sampled[:,0]/sampled[:,2],[.025,.975]).tolist(),summary=result,skill=float(delta.sum()/base.sum()),rain_dates=len(rainy),
                rainy_day_wins=sum(r["gain"]>0 for r in rainy),rainy_day_losses=sum(r["gain"]<0 for r in rainy),
                sign_reversals=int(sum(r["without_day_skill"]*delta.sum()<0 for r in daily)),days=daily)


def main():
    ph.cv2.setNumThreads(1)
    files=ph.extract.index_images((*ph.extract.RADAR_FOLDERS,*ph.extract.ENRICHED,ph.POINT/"cache/radar",
              ph.POINT/"cache/replication/radar",ph.POINT/"cache/calendar",*sorted(R.glob("*/cache/radar")),
              R/"20-revisions/work/feb-cache",R/"20-revisions/work/supplement"))
    lock=json.loads((ph.HERE/"phase-lock.json").read_bytes())
    previous=json.loads((ph.HERE/"phase-scores.json").read_bytes())
    unique={}
    out={}
    for period in ("winter","january","february","march"):
        rows,_,_=ph.dense(period,files)
        p=ph.g.base(rows,"finalist")
        q=ph.predict(rows,lock["winner"],lock["weight"])
        live=ph.g.base(rows,"reference")
        items=[]
        for r,a,b,c in zip(rows,p,q,live,strict=True):
            t=ph.g.issue_time(r["scan"])+15*ph.g.MINUTE
            point=(str(t.astimezone(ph.g.ZONE).date()),r["y"],a,b,c)
            if t in unique: raise ValueError("Duplicate target time across dense calendars")
            unique[t]=point
            items.append(point)
        report=analyze(items)
        np.testing.assert_allclose(report["summary"]["all"]["brier_phase"],previous["dense_"+period]["scores"]["challenger"]["brier"])
        out[period]=report
    out["pooled"]=analyze(list(unique.values()))
    (HERE/"timing-audit.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    for k,v in out.items():
        print(k,v["summary"]["all"]["n"],v["skill"],v["rain_dates"],v["rainy_day_wins"],v["rainy_day_losses"],v["sign_reversals"])
        if k=="pooled":print(v["summary"],max(v["days"],key=lambda d:d["gain"]),min(v["days"],key=lambda d:d["gain"]))

if __name__=="__main__":main()
