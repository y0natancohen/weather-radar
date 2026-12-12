"""Measure how much a single observed day can change the full matched-calendar ranking."""
from collections import defaultdict
import json
from sampling import HERE, load, m


def summarize(rows):
    days = defaultdict(list)
    for stamp, wet, growth, corrected in rows:
        day = stamp.astimezone(m.G.ZONE).date().isoformat()
        days[day].append((wet, (wet-growth)**2, (wet-corrected)**2))
    reference = sum(r[1] for group in days.values() for r in group)
    trial = sum(r[2] for group in days.values() for r in group)
    skill = 1 - trial/reference
    omitted = []
    for day, group in sorted(days.items()):
        denominator = reference - sum(r[1] for r in group)
        if denominator <= 0:
            raise ValueError("No reference loss outside omitted day")
        remaining = 1 - (trial-sum(r[2] for r in group))/denominator
        omitted.append(dict(day=day, wet=int(sum(r[0] for r in group)), cases=len(group), skill=remaining))
    return dict(skill=skill, days=len(days), sign_changes=sum(bool(r['skill']*skill<0) for r in omitted),
                largest_change=max(omitted,key=lambda r: abs(r['skill']-skill)), omissions=omitted)


if __name__ == '__main__':
    results = {name:summarize(rows) for name,rows,_ in load()}
    (HERE/'day-influence.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
