import json
from datetime import datetime, timedelta
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit, softmax

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "33-storms"))
import experiment as study


def templates(x, q, shares, method):
    base = np.column_stack((1-q, q[:, None]*shares))
    gates = {}
    if method != "gauge":
        gates["radar"] = np.tanh(3*(np.sqrt(x[:, 0])-np.sqrt(x[:, 1])))
    if method != "radar":
        gates["gauge"] = np.where(x[:, 6] == 0, 2*np.exp(-x[:, 5]/15)-1, 0.)
    deltas = []
    for gate in gates.values():
        for sign in [-1, 1]:
            mix = softmax(np.log(shares) + sign*gate[:, None]*np.array([-1.,-1.,0.,1.]), axis=1)
            deltas.append(np.column_stack((1-q, q[:, None]*mix))-base)
            if method == "occurrence":
                wet = expit(logit(q)+sign*gate)
                deltas.append(np.column_stack((1-wet, wet[:, None]*shares))-base)
    return base, np.stack(deltas, axis=-1)


def fit(base, deltas, y, w):
    errors = np.cumsum(base, axis=1)[:, :-1] - (y[:, None] <= np.arange(4))
    changes = np.cumsum(deltas, axis=1)[:, :-1, :]
    def quadratic(weight):
        weight = weight / weight.sum()
        linear = 2*np.einsum("i,ij,ijk->k", weight, errors, changes)/4
        hessian = np.einsum("i,ijk,ijl->kl", weight, changes, changes)/4
        return lambda b: 10000*(linear@b + b@hessian@b)
    objective = quadratic(w)
    dry = w*(y==0)
    dry_cost = quadratic(dry)
    dry_change = np.average(-deltas[:, 0], axis=0, weights=dry)
    constraints = [lambda b: 1-b.sum(), lambda b: -dry_cost(b)]
    if np.any(dry_change):
        constraints.append(lambda b: -10000*dry_change@b)
    n = deltas.shape[-1]
    result = minimize(objective, np.zeros(n), method="SLSQP", bounds=[(0,1)]*n,
                      constraints=[dict(type="ineq", fun=c) for c in constraints],
                      options=dict(ftol=1e-11, maxiter=500))
    if not result.success or min(c(result.x) for c in constraints)<-1e-8:
        raise ValueError(result.message)
    return result.x


def dry_days(t, mm, start):
    dates = [datetime.fromtimestamp(int(v)*60, study.prior.LOCAL).date() for v in t]
    clean = set()
    for day in set(dates):
        lo, hi = [study.prior.midnight(str(d))-start for d in (day,day+timedelta(days=1))]
        if 0 <= lo < hi <= len(mm) and np.all(mm[lo:hi]==0):
            clean.add(day)
    return np.array([d in clean for d in dates]), len(clean)


def main():
    batch = study.load()
    prior = study.prior
    coeff = json.loads((prior.HERE/"model.json").read_text())["growth_coefficients"]["15"]
    shares = np.array(prior.old_training()["baseline"]["15"][1:])
    shares /= shares.sum()
    mm, start, _ = study.gauge_inputs()
    models = {}
    report = {}
    selected = None
    for split, (t,y,g,w,x) in batch.items():
        q = prior.growth_probability(x[:, 0], coeff)
        clean, days = dry_days(t, mm, start)
        keep = w > 0
        results = {}
        for method in ("champion","radar","gauge","combined","occurrence"):
            base, delta = templates(x,q,shares,method)
            p = base
            if method != "champion":
                if split == "train":
                    models[method] = fit(base[keep],delta[keep],y[keep],w[keep])
                p = base + delta @ models[method]
            err = prior.ranked_errors(p,y).mean(axis=1)
            wet = (y>0) & keep
            dry = (y==0) & keep
            low = wet & (y<=2)
            stats = dict(rps=np.average(err,weights=w), wet=err[wet].mean(), dry=err[dry].mean(),
                         dry_prob=(1-p[dry,0]).mean(), low_pair=np.mean((p[low,1]/p[low,1:3].sum(1)-(y[low]==1))**2),
                         dry_day_prob=(1-p[clean,0]).mean(), dry_day_alert=((1-p[clean,0])>=.1).mean())
            if split == "confirmation" and method != "champion":
                stats["storm_metrics"] = study.metrics(p[keep],base[keep],t[keep],y[keep],g[keep],w[keep])
                stats["class_errors"] = [float(np.mean(err[keep & (y==i)])) for i in range(5)]
            results[method] = stats
        if split == "selection":
            baseline = results["champion"]
            eligible = [k for k,v in results.items() if all(v[m]<baseline[m]-1e-10 for m in ("rps","wet"))
                        and all(v[m]<=baseline[m]+1e-10 for m in ("dry","dry_prob","low_pair"))]
            selected = min(eligible,key=lambda k:results[k]["rps"]) if eligible else "champion"
        report[split] = dict(methods=results, dry_days=days, dry_day_targets=int(clean.sum()),
                             wet_targets=int(wet.sum()), storms=len(np.unique(g[wet])))
    report.update(selected=selected, coefficients={k:v.tolist() for k,v in models.items()})
    (HERE/"results.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
