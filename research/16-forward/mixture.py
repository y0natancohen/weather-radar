"""Learn blends on the complete historical winter, with four contiguous validation folds."""
import csv
from datetime import date, datetime, timedelta
import gzip
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent / "14-dense"))
import storm

G = storm.g
FAMILIES = ("unchanged","global","gauge_state","dry_rising")


def prediction_inputs(rows, obs, lock):
    base = G.base(rows,"finalist")
    live = G.base(rows,"reference")
    x, available = storm.dep.matrix(rows,obs,20)
    raw = storm.dep.forecast(x,rows,lock["raw_params"],storm.bounded.FAMILY)
    h, = {r["horizon"] for r in rows}
    candidate = storm.predict(lock["winner"],lock["beta"][str(h)],base,raw)
    # Gauge activity is the frozen 30-minute wet fraction ending 20 minutes before request.
    state = np.where(~available,"missing",np.where(x[:,0] > 0,"wet","dry"))
    rising = np.array([r["growth"] > r["lag5"] for r in rows])
    return base,live,candidate,state,rising


def assignment(family,state,rising):
    if family in ("global","unchanged"):
        return np.full(len(state),"all")
    if family == "dry_rising":
        return np.where((state == "dry") & rising,"arrival","keep")
    return state


def fit_groups(family,y,candidate,live,groups,train):
    coefs = {}
    for group in np.unique(groups):
        if family == "unchanged" or group in ("missing","keep"):
            coefs[str(group)] = 0.
            continue
        use = train & (groups==group)
        diff = live[use]-candidate[use]
        denominator = diff@diff
        coefs[str(group)] = float(np.clip((diff@(y[use]-candidate[use]))/denominator,0,1)) if denominator else 0.
    return coefs


def apply(candidate,live,groups,coefs):
    # A state absent from fitting carries no learned correction.
    weights = np.asarray([coefs.get(str(group),0.) for group in groups])
    return candidate + weights*(live-candidate)


def winter_rows(h,obs):
    rows = []
    end = datetime(2025,3,2,tzinfo=G.ZONE)
    with gzip.open(HERE.parent/"15-census/predictions.csv.gz","rt") as stream:
        for r in csv.DictReader(stream):
            target = G.issue_time(r["scan"]) + h*G.MINUTE
            if r["supported"]=="1" and target in obs and target<end:
                rows.append(dict(scan=r["scan"],horizon=h,w=1,y=int(obs[target]>0),
                                 growth=float(r[f"growth{h}"]),lag5=float(r[f"lag{h}"]),live=float(r[f"live{h}"])))
    return rows


def main():
    previous = json.loads((HERE.parent/"14-dense/lock.json").read_text())
    winter = G.load_minutes(cache=HERE.parent/"13-winter/cache/gauge")
    rows = winter_rows(15,winter)
    _,live,candidate,state,rising = prediction_inputs(rows,winter,previous)
    y = np.array([r["y"] for r in rows])
    folds = np.array([((G.issue_time(r["scan"])+15*G.MINUTE).astimezone(G.ZONE).date()-date(2025,1,5)).days//14 for r in rows])
    if set(folds)!={0,1,2,3}:
        raise ValueError("Incomplete four-fold winter calendar")
    cv,full = {},{}
    for family in FAMILIES:
        groups = assignment(family,state,rising)
        oof = np.empty(len(rows))
        for f in range(4):
            train = folds != f
            coefs = fit_groups(family,y,candidate,live,groups,train)
            oof[~train] = apply(candidate[~train],live[~train],groups[~train],coefs)
        cv[family] = float(np.mean((oof-y)**2))
        full[family] = fit_groups(family,y,candidate,live,groups,np.ones(len(rows),bool))
    winner = min(cv,key=cv.__getitem__)
    lock = dict(family=winner,coefficients=full[winner],winter_cv=cv,all_coefficients=full,n=len(rows))
    path=HERE/"mixture-lock.json"
    if path.exists() and json.loads(path.read_text())!=lock:
        raise ValueError("Mixture lock changed")
    path.write_text(json.dumps(lock,indent=2)+"\n")
    rows = [r for r in G.load("selection") if r["horizon"]==15]
    obs = G.load_minutes(HERE.parent/"07-point/cache/gauge")
    growth,live,candidate,state,rising = prediction_inputs(rows,obs,previous)
    p = apply(candidate,live,assignment(winner,state,rising),full[winner])
    pred = dict(growth=growth,live=live,challenger=p,weather_block=candidate)
    scores = G.evaluate(rows,pred,state!="missing",obs)
    (HERE/"mixture-selection.json").write_text(json.dumps(scores,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
