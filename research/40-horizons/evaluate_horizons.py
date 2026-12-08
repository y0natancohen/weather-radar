"""Compare strategies on matched issues within each horizon, then replay locked choices."""
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
# Import the local candidate module before loading historical modules with the same basename.
import models
import crosslead
import dataset

sys.path.insert(0, str(HERE.parent / "36-active-weather"))
from evaluate_active import day_groups

study = dataset.study
METHODS = ("baseline", "transfer15", "shared", "specialized", "partial_pool",
           "block_ensemble", "occurrence_only", "intensity_only", "trajectory_shared", "trajectory_specialized")


def save(name, obj):
    (HERE/name).write_text(json.dumps(obj, indent=2, allow_nan=False, default=lambda a:a.tolist())+"\n")


def choose(values):
    low = min(values.values())
    return next(k for k in METHODS if k in values and values[k]<=low+1e-10)


def guardrails(v, base):
    return (v["rps"] < base["rps"]-1e-10 and v["wet"] < base["wet"]-1e-10 and
            all(v[key]<=base[key]+1e-10 for key in ("dry","dry_risk","low_pair")))


def scores(p, y, w, active, days, common):
    err = study.prior.ranked_errors(p,y)
    loss = err.mean(axis=1)
    take = active & (w>0)
    wet, dry = take & (y>0), take & (y==0)
    low = take & (y>0) & (y<=2)
    rel = p[low,1]/p[low,1:3].sum(1)
    return dict(rps=np.average(loss[take],weights=w[take]), wet=loss[wet].mean(), dry=loss[dry].mean(),
                dry_risk=(1-p[dry,0]).mean(), low_pair=np.mean((rel-(y[low]==1))**2),
                dry_day_risk=(1-p[days=="dry",0]).mean(), dry_day_alert=(p[days=="dry",0]<=.9).mean(),
                active_threshold_briers=np.average(err[take],weights=w[take],axis=0),
                supported_active=loss[active].mean(), common_active=loss[common].mean(),
                mixed_day_rps=np.average(loss[days=="mixed"],weights=w[days=="mixed"]))


def main():
    splits = dataset.load()
    fitted = models.fit(splits["train"])
    trajectory = crosslead.fit(splits["train"])
    mm,start,_ = study.gauge_inputs()
    results = {}
    for split in ("selection","confirmation"):
        panels = splits[split]
        active = {h:(x[:,:3].max(1)>0)|(x[:,4]>0)|(x[:,6]>0) for h,(_,_,_,_,x) in panels.items()}
        shared_issues = set.intersection(*(set(t[active[h]]-h) for h,(t,*_) in panels.items()))
        by_h = {}
        for h,(t,y,g,w,x) in panels.items():
            use = active[h] & (w>0)
            common = np.isin(t-h,list(shared_issues))
            days,day_counts = day_groups(t,mm,start)
            preds = {**models.predict(fitted,h,x), **crosslead.predict(trajectory,h,t,x)}
            if set(preds)!=set(METHODS):
                raise ValueError(f"Unexpected candidates: {set(preds)^set(METHODS)}")
            leaderboard = {name:scores(preds[name],y,w,active[h],days,common) for name in METHODS}
            out = dict(scores=leaderboard,days=day_counts, active_wet=int((use&(y>0)).sum()),
                       active_dry_controls=int((use&(y==0)).sum()),common_active_issues=len(shared_issues),
                       supported_active=int(active[h].sum()),trajectory_coverage=crosslead.coverage(h,t,x))
            if split=="confirmation":
                comparisons = {}
                for key in dict.fromkeys([raw[h], guarded[h], joint, "transfer15"]):
                    detail = study.metrics(preds[key][use],preds["baseline"][use],t[use],y[use],g[use],w[use])
                    comparisons[key] = {k:detail[k] for k in ("ci","skill","storms","storms_improved","storms_worse")}
                    comparisons[key]["storm_detail"] = detail["storm_detail"]
                out["locked_comparisons"] = comparisons
            by_h[h] = out
        results[split]=by_h
        if split=="selection":
            raw, guarded = {}, {}
            for h,panel in by_h.items():
                stats=panel["scores"]
                raw[h]=choose({n:v["rps"] for n,v in stats.items()})
                eligible = {n:v["rps"] for n,v in stats.items() if guardrails(v,stats["baseline"])}
                guarded[h]=choose(eligible) if eligible else "baseline"
            joint=choose({n:np.mean([p["scores"][n]["rps"] for p in by_h.values()]) for n in METHODS})
            save("lock.json",dict(raw=raw,guarded=guarded,joint=joint,models=fitted,trajectory=trajectory))
    save("scores.json",results)


if __name__=="__main__":
    main()
