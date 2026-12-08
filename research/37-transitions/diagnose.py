"""Replay the phase 36 challenger around observed gauge transitions."""
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"36-active-weather"))
import evaluate_active as phase


def main():
    study = phase.study
    prior = study.prior
    mm, start, storm = study.gauge_inputs()
    t,y,g,w,x = study.load()["confirmation"]
    active = (x[:,:3].max(1)>0) | (x[:,4]>0) | (x[:,6]>0)
    coeff = json.loads((prior.HERE/"model.json").read_text())["growth_coefficients"]["15"]
    shares = np.array(prior.old_training()["baseline"]["15"][1:])
    shares /= shares.sum()
    base, delta = phase.trials.templates(x,prior.growth_probability(x[:,0],coeff),shares,"occurrence")
    fitted = json.loads((phase.HERE/"results.json").read_text())
    p = base.copy()
    p[active] += delta[active] @ np.array(fitted["models"]["full"])
    score = lambda pred: prior.ranked_errors(pred,y).mean(axis=1)
    no_gauge = base.copy()
    beta = np.array(fitted["models"]["full"])
    no_gauge[active] += delta[active,:,:4] @ beta[:4]
    gauge_effect = score(no_gauge)-score(p)
    gain = score(base)-score(p)
    wet_prob = 1-p[:,0]
    anchored = np.column_stack((p[:,0],wet_prob[:,None]*shares))
    occ_gain = score(base)-score(anchored)
    states = []
    owners = []
    for stamp,cls,event in zip(t,y,g,strict=True):
        i = stamp-start
        window = mm[i-15:i+16]
        if len(window)!=31 or not np.isfinite(window).all():
            states.append("incomplete")
            owners.append(int(event))
            continue
        past = np.flatnonzero(window[:15]>0)
        future = np.flatnonzero(window[16:]>0)
        if cls:
            state = {(False,False):"isolated",(False,True):"starting",(True,False):"ending",
                     (True,True):"continuing"}[bool(len(past)),bool(len(future))]
        else:
            state = {(False,False):"quiet",(False,True):"before",(True,False):"after",
                     (True,True):"gap"}[bool(len(past)),bool(len(future))]
            if len(past) or len(future):
                offset = min([int(z-15) for z in past]+[int(z+1) for z in future],key=abs)
                event = storm[stamp+offset]
        states.append(state)
        owners.append(int(event))
    states,owners = np.array(states),np.array(owners)
    def summarize(mask):
        if not mask.any():
            return dict(n=0)
        return dict(n=int(mask.sum()),rps_gain=float(gain[mask].mean()),
                    incremental_gauge_gain=float(gauge_effect[mask].mean()),
                    occurrence_only_gain=float(occ_gain[mask].mean()),
                    rain_probability_change=float((wet_prob[mask]-(1-base[mask,0])).mean()),
                    no_recent_gauge=int(np.sum((x[mask,6]==0)&(x[mask,4]==0))))
    def local(stamp):
        return datetime.fromtimestamp(int(stamp)*60,prior.LOCAL).isoformat()
    def describe(mask):
        return {s:summarize(mask & (states==s)) for s in ("isolated","starting","ending","continuing","before","after","gap","incomplete")}
    events=[]
    for event in np.unique(g[y>0]):
        mask=(g==event)&active
        all_tips=[stamp for stamp,e in storm.items() if e==event]
        events.append(dict(storm=int(event),first_tip=local(min(all_tips)),last_tip=local(max(all_tips)),
                           first_scored=local(t[mask].min()),last_scored=local(t[mask].max()),
                           wet=summarize(mask),phases=describe((owners==event)&active)))
    groups={}
    for name, predicate in [("loss",lambda v:v<0),("win",lambda v:v>0)]:
        ids=[entry["storm"] for entry in events if predicate(entry["wet"]["rps_gain"])]
        match=np.isin(owners,ids)&active
        groups[name]=dict(n_storms=len(ids),wet=summarize(match & (y>0)),dry_near=summarize(match & (y==0)),
                          phases=describe(match),gauge_quiet=summarize(match & (y>0) & (x[:,4]==0)&(x[:,6]==0)),
                          gauge_recent=summarize(match & (y>0) & (x[:,4]>0)))
    assert groups["loss"]["n_storms"]==7 and groups["win"]["n_storms"]==6
    (HERE/"diagnosis.json").write_text(json.dumps(dict(events=events,groups=groups),indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
