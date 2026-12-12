import json
from datetime import datetime, timedelta
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"35-wet-skill"))
import run_trials as trials

study = trials.study


def day_groups(t, mm, start):
    dates = [datetime.fromtimestamp(int(v)*60, study.prior.LOCAL).date() for v in t]
    labels = {}
    for d in set(dates):
        lo, hi = [study.prior.midnight(str(k))-start for k in (d,d+timedelta(days=1))]
        label = "incomplete"
        if 0 <= lo < hi <= len(mm) and np.all(np.isfinite(mm[lo:hi])):
            window = mm[lo:hi]
            label = "mixed" if window.min()==0 and window.max()>0 else "dry" if window.max()==0 else "wet"
        labels[d] = label
    return np.array([labels[d] for d in dates]), {k:list(labels.values()).count(k) for k in set(labels.values())}


def scores(p,y,w,mask):
    mask = mask & (w>0)
    dry = mask & (y==0)
    wet = mask & (y>0)
    errors = study.prior.ranked_errors(p,y).mean(1)
    return dict(rps=np.average(errors[mask],weights=w[mask]), wet=errors[wet].mean(),
                dry=errors[dry].mean(), dry_prob=(1-p[dry,0]).mean())


def main():
    prior = study.prior
    coeff = json.loads((prior.HERE/"model.json").read_text())["growth_coefficients"]["15"]
    shares = np.array(prior.old_training()["baseline"]["15"][1:])
    shares /= shares.sum()
    mm,start,_ = study.gauge_inputs()
    report = {}
    models = {}
    for split,(t,y,g,w,x) in study.load().items():
        active = (x[:,:3].max(1)>0) | (x[:,4]>0) | (x[:,6]>0)
        base,delta = trials.templates(x,prior.growth_probability(x[:,0],coeff),shares,"occurrence")
        days, counts = day_groups(t,mm,start)
        stats = {}
        for name, quiet_weight in [("champion",1),("full",1),("downweight",.1),("active_only",0)]:
            p = base.copy()
            if name != "champion":
                if split=="train":
                    weights = w*np.where(active,1,quiet_weight)
                    take = weights>0
                    models[name] = trials.fit(base[take],delta[take],y[take],weights[take])
                p[active] += delta[active] @ models[name]
            result = {key:scores(p,y,w,mask) for key,mask in
                      [("active",active),("mixed_days",days=="mixed"),("all",np.ones(len(y),bool))]}
            dry_day = days=="dry"
            result.update(dry_day_prob=(1-p[dry_day,0]).mean(), dry_day_alert=((1-p[dry_day,0])>=.1).mean())
            if split=="confirmation" and name==selected and selected!="champion":
                use = active & (w>0)
                result["active_uncertainty"] = study.metrics(p[use],base[use],t[use],y[use],g[use],w[use])
            stats[name] = result
        if split=="selection":
            ref = stats["champion"]["active"]
            eligible = [name for name,data in stats.items() if all(data["active"][k]<ref[k]-1e-10 for k in ("rps","wet"))
                        and all(data["active"][k]<=ref[k]+1e-10 for k in ("dry","dry_prob"))]
            selected = min(eligible,key=lambda name:round(stats[name]["active"]["rps"],12)) if eligible else "champion"
        first_wet = [np.flatnonzero(g==event)[np.argmin(t[g==event])] for event in np.unique(g[y>0])]
        report[split] = dict(methods=stats, days=counts, active_wet=int(sum(active & (y>0))), wet=int(sum(y>0)),
                             active_first_supported_wet=int(sum(active[first_wet])),
                             missing_only_wet=int(sum((y>0) & (x[:,:3].max(1)==0) & (x[:,4]==0) & (x[:,6]>0))),
                             active_storms=int(len(np.unique(g[active & (y>0)]))),
                             active_fraction=np.average(active,weights=w), quiet_weighted_wet_rate=np.average((y>0)[~active],weights=w[~active]),
                             active_wet_rate=np.average((y>0)[active],weights=w[active]))
    report.update(selected=selected,models={k:v.tolist() for k,v in models.items()})
    (HERE/"results.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
