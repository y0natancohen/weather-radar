"""Walk-forward +15 ordinal evaluation on the acquisition design's wet/dry study clock."""
from datetime import date, datetime, timedelta
import hashlib
import json

import numpy as np

import run as study


def dry_control(epoch_minute):
    digest = hashlib.blake2b(str(int(epoch_minute)).encode(), digest_size=4).digest()
    return digest[0] < 4


def month_starts(first, last):
    current = first
    while current <= last:
        following = (current.replace(day=28) + timedelta(days=4)).replace(day=1)
        yield current, following
        current = following


def bootstrap(blocks):
    rng = np.random.default_rng(32015)
    sampled = np.zeros((4000, 2))
    for month in blocks:
        sampled += month[rng.integers(len(month), size=(len(sampled), len(month)))].sum(axis=1)
    valid = sampled[:, 1] > 0
    return np.quantile(1 - sampled[valid, 0] / sampled[valid, 1], [.025, .975]).tolist()


def daily_rows(t, y, w, forecast, constant):
    radar_loss = study.ranked_errors(forecast, y).mean(axis=1)
    base_loss = study.ranked_errors(np.broadcast_to(constant, forecast.shape), y).mean(axis=1)
    day = np.array([datetime.fromtimestamp(int(v)*60, study.LOCAL).date().toordinal() for v in t])
    return np.column_stack((day, y, w, w*radar_loss, w*base_loss))


def scores(rows):
    day, y, w, r, c = rows.T
    observed = y.astype(int)
    weighted = np.bincount(observed, weights=w, minlength=5)
    return dict(n=len(rows), class_counts=study.counts(observed).tolist(),
                weighted_percent=(100*weighted/w.sum()).tolist(),
                dates_per_class=[len(set(day[observed==k])) for k in range(5)],
                wet_dates=len(set(day[observed>0])), radar_rps=float(r.sum()/w.sum()),
                reference_rps=float(c.sum()/w.sum()), skill=float(1-r.sum()/c.sum()))


def day_blocks(rows, day, following):
    block = np.zeros((((following-day).days+1)//2, 2))
    np.add.at(block, (rows[:,0].astype(int)-day.toordinal())//2, rows[:,3:5])
    return block


def compare_wet_mix(targets, labels, weights, raw, coeff, tab, fixed):
    wet = study.growth_probability(raw, coeff)
    expanded = np.array([study.wet_mix(row, chance) for row, chance in zip(tab, wet, strict=True)])
    reference = np.array([study.wet_mix(fixed, chance) for chance in wet])
    if not np.allclose(expanded[:,0], reference[:,0]):
        raise ValueError("Wet mix comparison changed the binary forecast")
    rows = daily_rows(targets, labels, weights, expanded, reference)
    onehot = np.eye(5)[labels]
    return rows, np.sum(weights[:,None]*((expanded-onehot)**2-(reference-onehot)**2), axis=0)


def evaluate():
    inputs = [study.HERE/"gauge.csv.gz", study.HERE/"radar.csv.gz", study.HERE.parent/"07-point/lock.json"]
    snapshot = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}
    start, truth = study.gauge()
    all_stamps = np.arange(start, start+len(truth))
    end_day = datetime.fromtimestamp(int(all_stamps[-1])*60, study.LOCAL).date()
    raw_scans, raw_bins, raw_values = study.read_radar(include_growth=True)[15]
    scans, targets, bins, outcomes = study.match(raw_scans, raw_bins, 15, start, truth)
    coeff = json.loads((study.HERE.parent/"07-point/lock.json").read_text())["finalist"]
    if coeff["spec"]["name"] != "growth" or coeff["spec"]["columns"] != ["growth"]:
        raise ValueError("Unexpected binary growth lock")
    frozen = coeff["maps"]["10/15"]
    fixed = study.old_training()["baseline"]["15"]
    mix_rows, mix_blocks, mix_months = [], [], {}
    mix_brier_diff = np.zeros(5)
    periods = {}
    pooled, blocks = [], []
    for day, following in month_starts(date(2023,12,1), end_day):
        name = day.strftime("%Y-%m")
        lo, hi = study.midnight(str(day)), study.midnight(str(following))
        eval_times = np.arange(lo+40, min(hi-2, int(all_stamps[-1])+1), 5, dtype=np.int64)
        eval_times = eval_times[(eval_times>=start) & (eval_times<start+len(truth))]
        valid = truth[eval_times-start] >= 0
        eval_times = eval_times[valid]
        eval_y = truth[eval_times-start]
        dry = np.fromiter(map(dry_control, eval_times), bool, count=len(eval_times))
        chosen = (eval_y>0) | dry
        candidate_times = eval_times[chosen]
        info = periods[name] = dict(gauge_grid=len(eval_times), requested=study.counts(eval_y[chosen]).tolist())
        selected = (targets % 5 == 0) & (scans-15 >= lo) & (targets+2<hi) & np.isin(targets,candidate_times)
        info["supported"] = study.counts(outcomes[selected]).tolist()
        if not selected.any():
            info["status"] = "no supported sampled targets"
            continue
        train = study.training_mask(scans-15, targets+2, lo)
        training_counts = study.counts(outcomes[train])
        info["training_counts"] = training_counts.tolist()
        if min(training_counts)==0:
            info["status"] = "earlier radar lacks at least one class"
            continue
        past = (truth>=0) & study.training_mask(all_stamps-2, all_stamps+2, lo)
        prior = study.counts(truth[past]) + 0.5
        prior /= prior.sum()
        model = study.table(bins[train], outcomes[train], prior)
        ids, y = targets[selected], outcomes[selected]
        if len(set(ids)) != len(ids) or not np.array_equal(truth[ids-start],y):
            raise ValueError("Rolling clock mismatch")
        rows = daily_rows(ids, y, np.where(y>0, 1, 64), model[bins[selected]], prior)
        info.update(status="scored", **scores(rows))
        pooled.append(rows)
        blocks.append(day_blocks(rows,day,following))

        if day < date(2026,1,1):
            continue
        disjoint = study.training_mask(scans[selected]-15, ids+2, hi)
        if not disjoint.any():
            continue
        matched_scans = scans[selected][disjoint]
        indices = np.searchsorted(raw_scans, matched_scans)
        if not np.array_equal(raw_scans[indices], matched_scans):
            raise ValueError("Growth probabilities missing on paired scans")
        yy = y[disjoint]
        aux, difference = compare_wet_mix(ids[disjoint], yy, np.where(yy>0,1,64),
                                           raw_values[indices], frozen, model[bins[selected][disjoint]], fixed)
        mix_rows.append(aux)
        mix_blocks.append(day_blocks(aux, day, following))
        mix_months[name] = scores(aux)
        mix_brier_diff += difference
    if not pooled:
        raise ValueError("No fully trainable month")
    result = scores(np.concatenate(pooled))
    result["skill_ci"] = bootstrap(blocks)
    joined = np.concatenate(mix_rows)
    wet_mix = scores(joined)
    wet_mix["skill_ci"] = bootstrap(mix_blocks)
    wet_mix["brier_difference_per_class"] = (mix_brier_diff/joined[:,2].sum()).tolist()
    if snapshot != {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}:
        raise RuntimeError("Input archive changed during evaluation; retry with the completed inventory")
    return dict(months=periods, pooled=result, wet_mix=wet_mix, wet_mix_months=mix_months,
                protected_dates=study.TEST, earliest_test="2023-12-01", last_gauge=str(end_day),
                input_hashes=snapshot)


def report(data):
    pooled = data["pooled"]
    a, b = pooled["skill_ci"]
    txt = ["# Month-by-month +15-minute transfer", "",
           f"At the Tel Aviv Coast gauge, {pooled['n']:,} matched forecast targets spanning {pooled['wet_dates']} wet dates yield weighted ranked probability error {pooled['radar_rps']:.6f}. The previous-date gauge frequency baseline scores {pooled['reference_rps']:.6f}. The relative reduction is {pooled['skill']:+.2%} (paired 95% interval {a:+.2%} to {b:+.2%}).",
           "", "Each month's model uses radar and gauge windows completed strictly before the month began. All models exclude February 2026 and November 23–December 6, 2026 from training. Past months outside those dates can later become training data. New storms on adjacent dates can share weather systems. Scores use measured five-class labels, a ten-minute radar age and the five-minute issue grid. Replay does not establish historical receipt times.",
           "", "Each verification month keeps every wet grid target and dry grid targets satisfying the same fixed hash rule as the acquisition schedule (4/256). Wet targets receive weight 1 and dry targets weight 64. Both models score identical verified sequences. Arbitrary additional cached dry minutes are excluded. Missing imagery can vary with weather, so weights correct the sampling design only. Intervals resample two-day blocks within each scored calendar month. Dry-only months are identified by zero wet dates.",
           "", "| Month | Requested | Matched | Wet dates | Radar RPS | Earlier frequencies RPS | Skill |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    for k, m in data["months"].items():
        fields = [k, str(sum(m["requested"])), str(sum(m["supported"]))]
        if m["status"]=="scored":
            fields += [str(m["wet_dates"]), f"{m['radar_rps']:.6f}", f"{m['reference_rps']:.6f}", f"{m['skill']:+.2%}"]
        else:
            fields += ["—","—","—",m["status"]]
        txt.append("| "+" | ".join(fields)+" |")
    txt.extend(["", "Unweighted class counts in display order: "+", ".join(map(str,pooled['class_counts']))+".",
                "Distinct dates per class in the same order: "+", ".join(map(str,pooled['dates_per_class']))+".",
                "", "[Machine-readable coverage and results](rolling.json)"])
    mix = data["wet_mix"]
    mi, ma = mix["skill_ci"]
    txt.extend(["","## Conditional rain intensity", "",
                f"On {mix['n']} previously observed archive targets across {mix['wet_dates']} wet dates, the expanded intensity mix had RPS {mix['radar_rps']:.7f} and the fixed mix had {mix['reference_rps']:.7f}. Relative skill was {mix['skill']:+.2%} (paired two-day 95% interval {mi:+.2%} to {ma:+.2%}). Very light and Light outcomes occurred on {mix['dates_per_class'][1]} and {mix['dates_per_class'][2]} dates.",
                "", "Both predictions retain the same frozen calibrated-growth probability of a measurable wet minute. The first distributes it among wet classes by the expanding radar-bin table. The comparator uses wet-class proportions from the original two training panels. Verification starts January 2026, after all original fitting dates. February and November 23–December 6 are excluded, including input and verification windows crossing their boundaries. These dates support exploratory historical transfer. The acquisition design and two-day uncertainty calculation are the same as above.",
                "", "| Month | Cases | Wet dates | Expanded mix RPS | Fixed mix RPS | Skill |",
                "|---|---:|---:|---:|---:|---:|"])
    for month, v in data['wet_mix_months'].items():
        txt.append(f"| {month} | {v['n']} | {v['wet_dates']} | {v['radar_rps']:.7f} | {v['reference_rps']:.7f} | {v['skill']:+.2%} |")
    return "\n".join(txt)+"\n"


if __name__=="__main__":
    data = evaluate()
    (study.HERE/"rolling.json").write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    (study.HERE/"ROLLING.md").write_text(report(data))
    print(data['pooled'],flush=True)
