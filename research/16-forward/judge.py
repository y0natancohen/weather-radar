"""Verify both frozen forecasts on the complete forward clocks, with season-stratified intervals."""
from collections import defaultdict
import csv
from datetime import datetime, timedelta
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
sys.path.insert(0, str(RESEARCH / "11-gauge"))
import trial as gauge
from judge_point import ZONE, gain_intervals
from observations import load_minutes
from tournament import predict

PERIODS = {"january": (datetime(2026, 1, 19, tzinfo=ZONE), datetime(2026, 2, 1, tzinfo=ZONE)),
           "march": (datetime(2026, 3, 1, tzinfo=ZONE), datetime(2026, 3, 16, tzinfo=ZONE))}
MODELS = ("growth", "live", "challenger")
MINUTE = timedelta(minutes=1)
FLAGS = {"0": False, "1": True}
HORIZONS = (5, 15)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def clock():
    for period, (start, end) in PERIODS.items():
        scan = start + 70 * MINUTE
        while scan + 15*MINUTE < end:
            yield period, scan
            scan += 5*MINUTE


def read(path, obs):
    result = {h: [] for h in HORIZONS}
    manifest = json.loads((HERE/"manifest.json").read_text())
    states = {r["scan"]:r["supported"] for r in manifest["rows"]}
    with gzip.open(path, "rt") as stream:
        for raw, (period, scan) in zip(csv.DictReader(stream), clock(), strict=True):
            stamp = scan.strftime("%Y%m%d%H%M")
            if raw["period"] != period or stamp != raw["scan"]:
                raise ValueError(f"Wrong clock at {stamp}")
            history = all(scan-(10+j)*MINUTE in obs for j in range(60))
            supported = FLAGS[raw["supported"]]
            if FLAGS[raw["history"]] != history or states[stamp] != supported:
                raise ValueError(f"Forecast inputs changed for {stamp}")
            for h in HORIZONS:
                target = scan + (10+h)*MINUTE
                eligible = target < PERIODS[period][1]
                if FLAGS[raw[f"eligible{h}"]] != eligible or datetime.fromisoformat(raw[f"target{h}"]) != target:
                    raise ValueError(f"Unexpected verification minute at {stamp} +{h}")
                amount = obs.get(target) if eligible else None
                y = int(amount > 0) if amount is not None else None
                if raw[f"y{h}"] != (str(y) if y is not None else ""):
                    raise ValueError(f"Unexpected observed increment at {target}")
                preds = {}
                for model in MODELS:
                    value = raw[f"p_{model}{h}"]
                    if supported and eligible:
                        p = float(value)
                        if not 0 < p < 1:
                            raise ValueError(f"Invalid {model} probability at {stamp} +{h}")
                        preds[model] = p
                    elif value != "":
                        raise ValueError(f"Unexpected probability at {stamp} +{h}")
                if eligible:
                    result[h].append(dict(period=period, target=target, scan=stamp, horizon=h, y=y,
                                          supported=supported, history=history, w=1, **preds))
    return result


def coverage(rows):
    observed = [r for r in rows if r["y"] is not None]
    paired = [r for r in observed if r["supported"]]
    return dict(planned=len(rows), labels=len(observed), radar=sum(r["supported"] for r in rows),
                paired=len(paired), paired_fraction=len(paired)/len(rows), wet_labels=sum(r["y"] for r in observed),
                wet_paired=sum(r["y"] for r in paired), paired_gauge_histories=sum(r["history"] for r in paired))


def score(rows, obs, periods):
    if not rows:
        return None
    probs = {m:np.asarray([r[m] for r in rows]) for m in MODELS}
    y = np.asarray([r["y"] for r in rows])
    metrics = gauge.evaluate(rows, probs, np.array([r["history"] for r in rows]), obs)
    err = np.column_stack([(probs[m]-y)**2 for m in MODELS])
    sums = np.column_stack([np.ones(len(rows)),err])
    blocks = []
    for period in periods:
        start, end = PERIODS[period]
        mask = np.array([r["period"]==period for r in rows])
        indices = [(r["target"].date()-start.date()).days//2 for r in rows if r["period"]==period]
        totals = np.zeros((((end-start).days+1)//2,4))
        np.add.at(totals, np.array(indices, dtype=int), sums[mask])
        blocks.append(totals)
    gain = gain_intervals(blocks)
    metrics.update(gain_vs_growth=gain["reference"], gain_vs_live=gain["climatology"])
    edges = (0,.01,.025,.05,.1,.2,.4,.6,.8,1.)
    for m,p in probs.items():
        metrics["scores"][m]["calibration"] = []
        for lo,hi in zip(edges[:-1],edges[1:]):
            mask = (p>=lo)&(p<hi)
            if mask.any():
                metrics["scores"][m]["calibration"].append(dict(lo=lo,hi=hi,n=int(mask.sum()),
                    forecast=float(p[mask].mean()), observed=float(y[mask].mean())))
    metrics["tail_context"] = {}
    for key, outcome in (("high_probability_dry", 0), ("low_probability_wet", 1)):
        candidates = np.flatnonzero(y == outcome)
        if not len(candidates):
            continue
        p = probs["challenger"]
        ordered = candidates[np.argsort(-p[candidates] if not outcome else p[candidates], kind="stable")]
        cutoff = p[ordered[min(19,len(ordered)-1)]]
        tail = candidates[p[candidates] >= cutoff if not outcome else p[candidates] <= cutoff]
        traces = [[obs.get(rows[i]["target"]+j*MINUTE) for j in range(-5,6) if j] for i in tail]
        complete = [samples for samples in traces if None not in samples]
        i = ordered[0]
        metrics["tail_context"][key] = dict(n=int(len(tail)), complete=len(complete),
            other_wet=sum(any(samples) for samples in complete), cutoff=float(cutoff),
            extreme_target=rows[i]["target"].isoformat(), extreme_probability=float(p[i]),
            extreme_trace=[obs.get(rows[i]["target"]+j*MINUTE) for j in range(-5,6)])
    gain_delta = err[:,0]-err[:,2]
    metrics["gain_contributions"] = {}
    for key, mask in (("dry", y==0), ("wet", y==1),
                      ("incomplete_input_gauge", np.array([not r["history"] for r in rows]))):
        metrics["gain_contributions"][key] = dict(n=int(mask.sum()), contribution=float(gain_delta[mask].sum()/len(y)))
    daily = defaultdict(lambda: np.zeros(4))
    for r, loss in zip(rows,sums):
        daily[r["target"].date().isoformat()] += loss
    metrics["day_influence"] = {}
    total = sums.sum(axis=0)
    for i,m in enumerate(MODELS[:2], start=1):
        leave = {d:float(1-(total[3]-v[3])/(total[i]-v[i])) for d,v in daily.items() if total[i]>v[i]}
        if leave:
            metrics["day_influence"][m]=dict(minimum=min(leave.values()), maximum=max(leave.values()),
                minimum_when_removed=min(leave,key=leave.__getitem__), maximum_when_removed=max(leave,key=leave.__getitem__),
                reversals=sum(bool(s*(total[i]-total[3])<0) for s in leave.values()))
    by_scan = {r["scan"]:r for r in rows}
    for c in metrics["cases"].values():
        r = by_scan[c["scan"]]
        c.update(live=r["live"], history=r["history"], radar=r["supported"])
    return metrics


def main():
    path = HERE/"predictions.csv.gz"
    manifest = json.loads((HERE/"manifest.json").read_text())
    gauge_dir = HERE/"cache/gauge"
    if manifest["gauge_sha256"] != {p.name:digest(p) for p in gauge_dir.glob("minute-*.json.gz")}:
        raise ValueError("Gauge archive changed")
    obs = load_minutes(cache=gauge_dir)
    all_rows = read(path,obs)
    climate = json.loads((RESEARCH/"07-point/lock.json").read_text())["climatology"]
    horizons = {}
    for h,rows in all_rows.items():
        result = {}
        fallback = float(predict([dict(age=10,horizon=h,features={})],climate)[0])
        for group in [*PERIODS, "pooled"]:
            periods = tuple(PERIODS) if group=="pooled" else (group,)
            planned = [r for r in rows if r["period"] in periods]
            known = [r for r in planned if r["y"] is not None]
            paired = [r for r in known if r["supported"]]
            filled = [r if r["supported"] else dict(r,**{m:fallback for m in MODELS}) for r in known]
            result[group] = dict(coverage=coverage(planned), paired=score(paired,obs,periods),
                                 fallback_probability=fallback, fallback=score(filled,obs,periods))
        pooled = result["pooled"]["paired"]
        signs = {k: result[k]["paired"] is not None and all(
            result[k]["paired"]["gain_vs_"+m]["brier_gain"]>0 for m in MODELS[:2]) for k in PERIODS}
        checks = dict(positive_period_signs=signs, pooled_positive_intervals=pooled is not None and all(
            pooled["gain_vs_"+m]["ci"][0]>0 for m in MODELS[:2]), five_wet_dates=pooled is not None and pooled["wet_days"]>=5)
        checks["quantitative_gate"] = all(signs.values()) and checks["pooled_positive_intervals"] and checks["five_wet_dates"]
        result["checks"] = checks
        result["block_counts"] = {k:((end-start).days+1)//2 for k,(start,end) in PERIODS.items()}
        horizons[h] = result
    result = dict(predictions_sha256=digest(path), manifest_sha256=digest(HERE/"manifest.json"),
                  model_hashes={m:digest(RESEARCH/m/"lock.json") for m in ("07-point","12-departure","14-dense")},
                  prior_exact_minute_evaluation=dict(reused_dates=27, total_dates=28,
                      source="07-point/phase-replication.md", new_date="2026-03-15"),
                  horizons=horizons)
    temp = HERE/"results.json"
    temp.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
