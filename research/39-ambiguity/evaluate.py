from pathlib import Path
import json
import sys

import numpy as np
from scipy.special import expit, logit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "37-transitions"))
import compare

study = compare.study
trials = compare.active_eval.trials
METHODS = ("neighborhood", "disagreement", "combined")


def candidate_offsets(x, original, active):
    radar = x[:, :3].max(axis=1) > 0
    gauge = x[:, 4] > 0
    signed = (radar.astype(float) - gauge.astype(float)) * (x[:, 6] == 0)
    signals = {
        "contrast": np.sqrt(x[:, 2]) - np.sqrt(x[:, 0]),
        "disagreement": signed,
        "constant": np.ones(len(x)),
    }
    q = 1 - original[:, 0]
    proportions = original[:, 1:] / q[:, None]
    def offsets(names):
        terms = []
        for name in names:
            for sign in (-1, 1):
                wet = expit(logit(q) + sign * signals[name])
                adjusted = np.column_stack((1-wet, wet[:, None]*proportions))
                terms.append((adjusted-original)*active[:,None])
        return np.stack(terms, axis=-1)
    return signed, {
        "neighborhood": offsets(("contrast", "constant")),
        "disagreement": offsets(("disagreement", "constant")),
        "combined": offsets(("contrast", "disagreement", "constant")),
    }


def main():
    lock = json.loads((compare.HERE / "lock.json").read_text())
    mm, start, _ = study.gauge_inputs()
    fitted, report = {}, {}
    for split,(t,y,g,w,x) in study.load().items():
        q = study.prior.growth_probability(x[:,0], lock["growth_coefficients"])
        base,delta = trials.templates(x,q,np.array(lock["wet_shares"]),"occurrence")
        active,prior_models = compare.forecasts(x,base,delta,np.array(lock["coefficients"]))
        original = prior_models["original"]
        models = {"champion":base, "original":original}
        signed, offsets = candidate_offsets(x,original,active)
        for name in METHODS:
            if split == "train":
                take = w > 0
                fitted[name] = trials.fit(original[take], offsets[name][take], y[take], w[take])
            models[name] = original + offsets[name] @ fitted[name]
        days,_ = compare.active_eval.day_groups(t,mm,start)
        dry_days = days == "dry"
        phase = {}
        for name,p in models.items():
            score = compare.active_eval.scores(p,y,w,active)
            score["disagreement"] = compare.active_eval.scores(p,y,w,signed!=0)
            pair = active & (w>0) & ((y==1)|(y==2))
            score["light_pair_brier"] = ((p[pair,1]/p[pair,1:3].sum(1)-(y[pair]==1))**2).mean()
            score["dry_day_risk"] = (1-p[dry_days,0]).mean()
            score["dry_day_alert"] = ((1-p[dry_days,0])>=.10).mean()
            if split=="confirmation" and name==selected:
                use = active & (w>0)
                detail = study.metrics(p[use],base[use],t[use],y[use],g[use],w[use])
                score["overall_gain_ci"] = detail["ci"]
                score["storms_improved"] = detail["storms_improved"]
                score["storms"] = detail["storms"]
            phase[name] = score
        if split=="selection":
            ref = phase["champion"]
            eligible = [name for name,v in phase.items()
                        if all(v[k]<ref[k]-1e-10 for k in ("rps","wet"))
                        and all(v[k]<=ref[k]+1e-10 for k in ("dry","dry_prob","light_pair_brier"))]
            selected = min(eligible,key=lambda name:round(phase[name]["rps"],10)) if eligible else "champion"
        counts = {key:[int(sum((signed==v)&(w>0)&(y==0))),int(sum((signed==v)&(y>0)))]
                  for key,v in (("radar_only",1),("gauge_only",-1))}
        report[split] = dict(models=phase,disagreement_dry_wet_counts=counts)
    report.update(selected=selected,coefficients={k:v.tolist() for k,v in fitted.items()})
    (HERE/"results.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
