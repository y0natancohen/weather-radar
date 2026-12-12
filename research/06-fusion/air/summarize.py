"""Write the paired source evidence and error examples from frozen outputs."""
import json
from pathlib import Path
from datetime import datetime,timedelta
import numpy as np
HERE=Path(__file__).resolve().parent
def read(n):return json.loads((HERE/(n+'.json')).read_text())
def main():
    dev,sel,test,support,lock,verdict,stress=[read(n) for n in ('development','selection','blind','support','locked','verdict','timing-stress')]
    base=test['arms']['parent']['metrics']; new=test['arms']['winner']['metrics']; err=read('blind-errors')
    lines=['# Airport reports and balloon soundings for Tel Aviv',
           '',f"**Decision: {verdict['verdict']}.** Frozen selection winner: {lock['name']} ({lock['terms']}). All numbers compare adding measured weather to the prior combined growth radar model. A separate holdout assessed in an earlier radar study supplies diagnostic rankings here; a fresh multi-source season is required for independent confirmation.",
           '',f"Radar matched cases: {dev['accepted']} development, {sel['accepted']} selection, {test['accepted']} held-out cases. {len(dev['arms'])-1} single-family configurations on development; four fixed source/combination competitors on selection. METAR coverage: {dev['metar_available']}/{dev['accepted']}, {sel['metar_available']}/{sel['accepted']}, {test['metar_available']}/{test['accepted']}. Balloon coverage: {dev['sonde_available']}/{dev['accepted']}, {sel['sonde_available']}/{sel['accepted']}, {test['sonde_available']}/{test['accepted']}. Missing sources retain the paired radar prediction.",
           '','| Fixed source version | Selection ΔCSI at 15 min | Held-out ΔCSI at 15 min | Held-out 30 min | Held-out 60 min |','|---|---:|---:|---:|---:|']
    for nm in ('airport','balloon','cross_source','joint'):
        v=sel['arms'][nm]['delta'];t=test['arms'][nm]['delta']
        lines.append(f"| {nm} | {v['gain15']:+.5f} | {t['gain15']:+.5f} | {t['gain30']:+.5f} | {t['gain60']:+.5f} |")
    lines.extend(['',f"Primary 15-minute result: {base['weighted'][2]:.5f} → {new['weighted'][2]:.5f}, uncertainty interval {verdict['paired_interval'][0]:+.5f} to {verdict['paired_interval'][1]:+.5f}. At the home pixel: {base['home'][2]} → {new['home'][2]}.",
        '','## What changed at wrong pixels','','| Source | New FP | Fixed FP | New FN | Fixed FN |','|---|---:|---:|---:|---:|'])
    for name in ('airport','balloon','cross_source','joint'):
        cases=[e for e in err if e['arm']==name]
        v=[sum(e[k] for e in cases) for k in ('new_fp','fixed_fp','new_fn','fixed_fn')]
        lines.append(f"| {name} | "+' | '.join(map(str,v))+' |')
    lines.extend(['','For the selected model, these are the largest central error changes per six-hour origin. Histories are binary echoes at a fixed pixel, ordered −15, −10, −5, 0 minutes and then +5, +10, +15, +30, +60.'])
    for key,tag in [('new_fp','new_false_alarm'),('new_fn','new_miss')]:
        e=max((e for e in err if e['arm']=='winner'),key=lambda e:e[key],default=None)
        if not e or e[key]==0:continue
        c=next(x for x in e['examples'] if x['type']==tag)
        lines.append(f"- {e['origin']} local, {e[key]} {tag.replace('_',' ')} central pixels. Example grid ({c['x']},{c['y']}) moved {c['base']:.3f} → {c['candidate']:.3f}. History {c['past']}, verification sequence {c['future']}.")
    lines.extend(['','## Added-source timing and development lessons','',
       'Airport wind steering was detrimental on development even at the smallest tested nudge. The airport rain flag, humidity and pressure tendency also failed as uniform, positive score boosts. Spatially transporting an older airport report provided little coverage of the central rain band. Source-by-source selection was learned on development; the score above covers every origin including when features were missing.',
       '',f"Realistic lag stress changed the frozen 15-minute gain to {stress['delayed']['delta']['gain15']:+.5f}; intentionally stale (48h) reports gave {stress['stale48']['delta']['gain15']:+.5f}. Neither stress case influenced selection.",
       '','[Source details](sources.md) · [Registered choices](registration.md) · [Paired scores](blind.json) · [Per-origin flips, meteorology and pixel sequences](blind-errors.json) · [Coverage and wet days](support.json) · [Machine-readable weather features](signals.csv)'])
    (HERE/'README.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()
