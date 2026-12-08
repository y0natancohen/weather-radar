"""Count measured 0.1 mm examples in the five-class study calendars."""
from collections import Counter
from datetime import datetime
from pathlib import Path
import json

from data import MIN, PERIODS, TZ, gauge, load


def summarize(times):
    days = Counter(t.astimezone(TZ).date().isoformat() for t in times)
    return dict(count=sum(days.values()), days=len(days), busiest=days.most_common(3))


def profile(splits):
    obs = gauge()
    all_times, eligible, positives, matched = [], [], [], []
    weights = []
    for split in splits:
        start, end = [datetime.fromisoformat(v).replace(tzinfo=TZ) for v in PERIODS[split]]
        times = [t for t in obs if start <= t < end]
        all_times.extend(times)
        for t in times:
            if not start <= t-2*MIN or t+2*MIN >= end:
                continue
            values = [obs.get(t+i*MIN) for i in range(-2,3)]
            if None in values:
                continue
            eligible.append(t)
            if obs[t] > 0 and sum(round(v*10) for v in values) == 1:
                positives.append(t)
        rows, _ = load(split)
        matched.extend(r for r in rows if r['horizon']==15)
        weights.extend(r['weight'] for r in rows if r['horizon']==15 and r['allowed']==[1,2])
    pos = set(positives)
    if len(set(all_times)) != len(all_times):
        raise ValueError("Calendars overlap")
    hits = [datetime.fromisoformat(r['target']) for r in matched if r['allowed']==[1,2]]
    if set(hits) != {datetime.fromisoformat(r['target']) for r in matched} & pos:
        raise ValueError("Raw gauge and matched labels differ")
    return dict(observed_minutes=len(all_times), wet=sum(obs[t]>0 for t in all_times),
                raw_one=summarize(t for t in all_times if obs[t]==0.1),
                five_minute_eligible=len(eligible), very_light=summarize(positives),
                on_grid=summarize(t for t in positives if t.minute%5==0),
                matched_forecasts=len(matched), matched=summarize(hits),
                weighted_prevalence=sum(weights)/sum(r['weight'] for r in matched))


if __name__ == '__main__':
    results = {name:profile(splits) for name,splits in
               {'training':['train_old','train'], 'evaluation':['february','november']}.items()}
    print(json.dumps(results, indent=2))
