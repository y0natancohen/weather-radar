"""Score the phase 37 lock on every eligible target outside its phase 33–36 splits."""
import json
from datetime import datetime
from unittest.mock import patch

import numpy as np

import compare

study = compare.study
HERE = compare.HERE


def main():
    lock = json.loads((HERE/"lock.json").read_text())
    used = study.load()
    used_times = np.concatenate([part[0] for part in used.values()])
    used_events = np.concatenate([part[2] for part in used.values()])
    with patch.object(study, "SPLITS", {"all": ("2023-12-01", "2026-12-09")}):
        all_rows = study.load()["all"]
    buffer_mask = ~np.isin(all_rows[0], used_times)
    t,y,g,w,x = (v[buffer_mask] for v in all_rows)
    if np.isin(g[g>0], used_events).any():
        raise ValueError("A buffer storm was used in an earlier split")
    base,delta = compare.active_eval.trials.templates(x,study.prior.growth_probability(x[:,0],lock["growth_coefficients"]),
                                                      np.array(lock["wet_shares"]),"occurrence")
    active, models = compare.forecasts(x,base,delta,np.array(lock["coefficients"]))
    out = {"selected":lock["selected"],"splits":{}}
    for name,mask in (("all",np.ones(len(y),bool)),("before_selection",t<study.prior.midnight("2026-01-02")),
                      ("after_selection",t>=study.prior.midnight("2026-01-02"))):
        take = mask & active & (w>0)
        info = {"rows":int(mask.sum()),"active_dry_controls":int(sum(take & (y==0))),
                "active_wet":int(sum(take & (y>0))),"models":{}}
        for method in ("champion",lock["selected"]):
            p = models[method]
            errors = study.prior.ranked_errors(p,y).mean(axis=1)
            info["models"][method] = {"active_rps":float(np.average(errors[take],weights=w[take])) if take.any() else None,
                                      "wet_rps":float(errors[take & (y>0)].mean()),
                                      "dry_rps":float(errors[take & (y==0)].mean()) if np.any(take & (y==0)) else None,
                                      "all_supported_active_rps":float(errors[active & mask].mean())}
        out["splits"][name]=info
    out["events"]=[]
    for event in np.unique(g[g>0]):
        entries = (g==event) & active
        scores = {k:study.score(models[k][entries],y[entries],w[entries]) for k in ("champion",lock["selected"])}
        out["events"].append({"id":int(event),"date":str(datetime.fromtimestamp(int(t[entries].min())*60,study.prior.LOCAL).date()),
                              "active_wet":int(entries.sum()),"models":scores})
    (HERE/"buffer_scores.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
