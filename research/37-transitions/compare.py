"""Replay fixed issue-time transition rules with the phase 36 fitted mixture."""
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"36-active-weather"))
import evaluate_active as active_eval

study = active_eval.study
METHODS = ("champion","original","reported_tip","onset_floor","floor_and_ceiling")


def forecasts(x, base, delta, coef):
    active = (x[:,:3].max(1)>0) | (x[:,4]>0) | (x[:,6]>0)
    known = x[:,6]==0
    original = base.copy()
    original[active] += delta[active] @ coef
    out = {"champion":base,"original":original,
           "reported_tip":np.where((known & (x[:,4]>0))[:,None],original,base)}
    onset = known & (x[:,4]==0) & (x[:,:3].max(1)>0)
    clearing = known & (x[:,3]==0) & (x[:,:2].max(1)==0)
    for key, cap in [("onset_floor",False),("floor_and_ceiling",True)]:
        p = original.copy()
        guard = (onset & (p[:,0]>base[:,0])) | (cap & clearing & (p[:,0]<base[:,0]))
        p[guard,1:] *= ((1-base[guard,0])/p[guard,1:].sum(1))[:,None]
        p[guard,0] = base[guard,0]
        p[~known] = base[~known]
        out[key] = p
    return active,out


def main():
    prior = study.prior
    coef = np.array(json.loads((HERE.parent/"36-active-weather/results.json").read_text())["models"]["full"])
    coeff = json.loads((prior.HERE/"model.json").read_text())["growth_coefficients"]["15"]
    shares = np.array(prior.old_training()["baseline"]["15"][1:])
    shares /= shares.sum()
    mm,start,_ = study.gauge_inputs()
    archive = study.load()
    losing = {event["storm"] for event in json.loads((HERE.parent/"36-active-weather/results.json").read_text())
              ["confirmation"]["methods"]["full"]["active_uncertainty"]["storm_detail"] if event["gain"]<0}
    report = {}
    for split in ("selection","confirmation"):
        t,y,g,w,x = archive[split]
        base,delta = active_eval.trials.templates(x,prior.growth_probability(x[:,0],coeff),shares,"occurrence")
        active, models = forecasts(x,base,delta,coef)
        dry_days,_ = active_eval.day_groups(t,mm,start)
        take = active & (w>0)
        result = {}
        for name,p in models.items():
            score = active_eval.scores(p,y,w,active)
            err = prior.ranked_errors(p,y).mean(1)
            score["dry_day_prob"] = (1-p[dry_days=="dry",0]).mean()
            score["dry_day_alert"] = ((1-p[dry_days=="dry",0])>=.1).mean()
            if split=="confirmation":
                detail = study.metrics(p[take],base[take],t[take],y[take],g[take],w[take])
                score["ci"] = detail["ci"]
                score["storms_improved"] = detail["storms_improved"]
                score["prior_losing_storms"] = [e for e in detail["storm_detail"] if e["storm"] in losing]
                score["prior_losing_wet_rps"] = err[np.isin(g,list(losing))].mean()
            result[name] = score
        report[split] = result
        if split=="selection":
            ref = result["champion"]
            eligible = [k for k,v in result.items() if v["rps"]<ref["rps"] and v["wet"]<ref["wet"]
                        and v["dry"]<=ref["dry"] and v["dry_prob"]<=ref["dry_prob"]]
            selected = min(eligible,key=lambda k:result[k]["rps"]) if eligible else "champion"
            lock = dict(selected=selected,coefficients=coef.tolist(),growth_coefficients=coeff,
                        wet_shares=shares.tolist(),selection=result)
            (HERE/"lock.json").write_text(json.dumps(lock,indent=2,allow_nan=False)+"\n")
    (HERE/"scores.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
