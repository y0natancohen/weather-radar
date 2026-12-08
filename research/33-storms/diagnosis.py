"""Controlled decomposition on the existing phase-32 confirmation calendars only."""
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "32-maximum"))
import run as prior

CUTS = ["any", "light_or_more", "moderate_or_more", "heavy"]


def binary_order(y, scores, weights):
    left = y == 1
    right = y == 2
    diff = scores[right, None] - scores[left][None, :]
    pair_weights = weights[right, None] * weights[left][None, :]
    return float(np.average((diff > 1.e-12) + .5 * (abs(diff) <= 1.e-12), weights=pair_weights))


def results(y, w, forecasts):
    low = (y == 1) | (y == 2)
    out = {}
    for name, p in forecasts.items():
        errors = prior.ranked_errors(p, y)
        cond = p[:, 2] / (p[:, 1] + p[:, 2])
        out[name] = dict(
            rps=float(np.average(errors.mean(axis=1), weights=w)),
            threshold_brier=dict(zip(CUTS, np.average(errors, axis=0, weights=w))),
            class_brier=np.average((np.eye(5)[y] - p)**2, axis=0, weights=w).tolist(),
            mean_forecast=np.average(p, axis=0, weights=w).tolist(),
            pair_brier=float(np.average((cond[low] - (y[low] == 2))**2, weights=w[low])),
            pair_auc=binary_order(y, cond, w),
            pair_mean_forecast=float(np.average(cond[low], weights=w[low])),
            pair_observed=float(np.average(y[low] == 2, weights=w[low])),
            rps_by_observed_class=[float(np.average(errors[y == k].mean(axis=1), weights=w[y == k])) for k in range(5)],
        )
    return out


def fit_and_replay():
    start, truth = prior.gauge()
    clock = start + np.arange(len(truth))
    scans, times, bins, labels = prior.match(*prior.read_radar()[15], 15, start, truth)
    compact = prior.old_training()
    fixed = np.array(compact["baseline"]["15"])
    coeff = json.loads((HERE.parent / "07-point/lock.json").read_text())["finalist"]["maps"]["10/15"]
    rows = []
    forecasts = {}
    snapshots = {}
    for panel, (cutoff, _) in prior.TEST.items():
        train = prior.training_mask(scans - 15, times + 2, cutoff)
        train_gauge = (truth >= 0) & prior.training_mask(clock - 2, clock + 2, cutoff)
        gauge_counts = prior.counts(truth[train_gauge]) + .5
        gauge_prior = gauge_counts / gauge_counts.sum()
        archive_prior = prior.counts(labels[train]) / train.sum()
        expanded = prior.table(bins[train], labels[train], gauge_prior)
        raw = prior.table(bins[train], labels[train], archive_prior)
        snapshots[panel] = dict(archive_prior=archive_prior.tolist(), gauge_prior=gauge_prior.tolist(),
                                small_prior=fixed.tolist(), expanded_bin=expanded.tolist())
        batch = [prior.relabel(r) for r in prior.load(panel)[0] if r["horizon"] == 15]
        for r in batch:
            k = prior.radar_bin(r)
            old = np.array(prior.predict(compact, r))
            g = prior.growth_probability(r["growth"], coeff)
            curves = dict(expanded=expanded[k], unanchored=raw[k], original=old,
                          growth_mix=prior.wet_mix(fixed, g), expanded_wet_mix=prior.wet_mix(expanded[k], g),
                          original_wet_expanded_intensity=prior.wet_mix(expanded[k], 1-old[0]),
                          expanded_wet_original_intensity=prior.wet_mix(old, 1-expanded[k,0]))
            for n, p in curves.items():
                forecasts.setdefault(n, []).append(p)
            rows.append(dict(r, panel=panel))
    return rows, {k: np.array(v) for k,v in forecasts.items()}, snapshots


def main():
    rows, forecasts, snapshots = fit_and_replay()
    y = np.array([r["label"] for r in rows])
    w = np.array([r["weight"] for r in rows])
    panels = np.array([r["panel"] for r in rows])
    saved = json.loads((HERE.parent / "32-maximum/scores.json").read_text())["15"]
    summary = {}
    for panel in [*prior.TEST, "pooled"]:
        take = np.ones(len(y), dtype=bool) if panel=="pooled" else panels==panel
        s = results(y[take], w[take], {k:p[take] for k,p in forecasts.items()})
        for name in ("expanded","original","growth_mix","expanded_wet_mix"):
            if abs(s[name]["rps"]-saved[panel][name]) > 1.e-12:
                raise ValueError(f"Failed reproduction: {panel} {name}")
        dates = np.array([r["target"][:10] for r in rows])
        summary[panel] = dict(n=int(take.sum()),counts=prior.counts(y[take]).tolist(),
                              dates_per_class=[len(set(dates[take & (y==i)])) for i in range(5)],
                              observed=np.average(np.eye(5)[y[take]],weights=w[take],axis=0).tolist(), models=s)
    pooled = summary["pooled"]["models"]
    rps = {k:v["rps"] for k,v in pooled.items()}
    wet_part = .5*((rps["expanded_wet_original_intensity"]-rps["original"]) +
                   (rps["expanded"]-rps["original_wet_expanded_intensity"]))
    total = rps["expanded"]-rps["original"]
    attribution = dict(wet_rps=wet_part,mix_rps=total-wet_part,wet_share=wet_part/total)
    if not abs((rps['expanded'] - rps['original']) - sum(
        pooled['expanded']['threshold_brier'][c]-pooled['original']['threshold_brier'][c] for c in CUTS
    )/4)<1e-12:
        raise ValueError("Threshold decomposition did not reconcile")
    losses = prior.ranked_errors(forecasts["expanded"],y).mean(axis=1)-prior.ranked_errors(forecasts["original"],y).mean(axis=1)
    low_mask = np.isin(y, (1, 2))
    from data import gauge as old_gauge
    station = old_gauge()
    cases = {}
    for i in np.flatnonzero(low_mask):
        target = datetime.fromisoformat(rows[i]["target"])
        tick = round(station[target]*10)
        shape = tuple(round(station[target+timedelta(minutes=j)]*10) for j in range(-2,3))
        if sum(shape) != y[i] or tick == 0:
            raise ValueError("Measured low-intensity class mismatch")
        key = f"observed_{y[i]}_target_tenths_{tick}"
        cases[key] = cases.get(key,0)+1
    low_diagnostics = dict(
        low_labels_by_center_amount=cases,
        one_tenth_at_target=sum(c for k,c in cases.items() if k.endswith("_1")),
        raw_growth_auc=binary_order(y,np.array([r["growth"] for r in rows]),w),
        raw_blend_auc=binary_order(y,np.array([(2*r["growth"]+r["live"]+r["max5"])/4 for r in rows]),w),
    )
    examples = []
    for k in (1,2):
        inds = np.flatnonzero(y==k)
        i = inds[np.argmax(losses[inds])]
        examples.append(dict(target=rows[i]["target"], label=prior.NAMES[k], bin=prior.radar_bin(rows[i]),
                             growth=float(rows[i]["growth"]), original=forecasts["original"][i].tolist(),
                             expanded=forecasts["expanded"][i].tolist(), champion=forecasts["growth_mix"][i].tolist()))
    payload = dict(panels=summary, training_snapshots=snapshots, attribution=attribution,
                   worst_low_class_examples=examples, low_diagnostics=low_diagnostics)
    (HERE/"diagnosis.json").write_text(json.dumps(payload,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
