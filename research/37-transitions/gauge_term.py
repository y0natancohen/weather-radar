"""Isolate the fitted gauge correction in quiet and receding conditions."""
import json
import numpy as np
from compare import HERE, active_eval, study, forecasts


def main():
    lock = json.loads((HERE/"lock.json").read_text())
    coeff = np.array(lock["coefficients"])
    shares = np.array(lock["wet_shares"])
    report = {}
    for split,(t,y,g,w,x) in study.load().items():
        if split=="train":
            continue
        q = study.prior.growth_probability(x[:,0],lock["growth_coefficients"])
        base,delta = active_eval.trials.templates(x,q,shares,"occurrence")
        active, models = forecasts(x,base,delta,coeff)
        original = models["original"]
        radar_only = base + delta[:,:,:4] @ coeff[:4]
        quiet = (x[:,6]==0) & (x[:,4]==0) & (x[:,:3].max(1)>0)
        fading = (x[:,6]==0) & (x[:,3]==0) & (x[:,0]<x[:,1])
        stats = {}
        for name, fraction in [("original",np.zeros(len(y))),("quiet",quiet.astype(float)),
                               ("fading",.5*fading),("both",np.maximum(quiet,.5*fading))]:
            p = original + (active*fraction)[:,None]*(radar_only-original)
            s = active_eval.scores(p,y,w,active)
            mask = active & (w>0)
            m = study.metrics(p[mask],base[mask],t[mask],y[mask],g[mask],w[mask])
            s.update(storms_improved=m["storms_improved"],ci=m["ci"],changed=int(sum(mask & (fraction>0))))
            stats[name] = s
        ref = active_eval.scores(base,y,w,active)
        if split=="selection":
            eligible = [k for k,v in stats.items() if all(v[m]<ref[m] for m in ["rps","wet"])
                        and all(v[m]<=ref[m] for m in ["dry","dry_prob"])]
            selected = min(eligible,key=lambda k:stats[k]["rps"]) if eligible else "champion"
        report[split] = stats
    report["selected"] = selected
    (HERE/"gauge-term.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
