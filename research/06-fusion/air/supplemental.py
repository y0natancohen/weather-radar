"""Audit source overlap, storm support and changes to pixel-level alerts."""
import json
from collections import Counter
import numpy as np
from air_study import CACHE,HERE,signals,clean,CENTRAL
def main():
    all_rows=signals()
    answer={}
    for split in ('dev','selection','blind','warning20','warning25'):
        folder=CACHE/split; stamps=json.loads((folder/'index.json').read_text())
        rows=Counter();ages={'metar':[],'sonde':[]};wdays={'metar':set(),'upper':set()}
        for s in stamps:
            r=all_rows[s]
            with np.load(folder/(s+'.npz')) as z:
                i=2 if len(z['minutes'])==5 else 0
                wet=z['truth'][i].astype(bool);nc=int(wet[CENTRAL].sum())
            for source,field in [('metar','metar_age_min'),('upper','sonde_age_min')]:
                if field in r:
                    rows[source+'_origins']+=1;rows[source+'_central_wet_pixels']+=nc
                    if nc:wdays[source].add(s[:8])
            for field in ages:
                if field+'_age_min' in r:ages[field].append(r[field+'_age_min'])
        answer[split]=dict(rows=dict(rows),age_percentiles={n:(np.percentile(x,[0,50,95,100]).tolist() if x else []) for n,x in ages.items()},
                          observed_wet_days={n:len(x) for n,x in wdays.items()})
    errs=[row for row in json.loads((HERE/'blind-errors.json').read_text()) if row['arm']=='winner']
    if errs:
        for name in ('new_fp','new_fn','fixed_fp','fixed_fn'):
            value=sum(e[name] for e in errs)
            answer['blind'][name]=value
            answer['blind']['largest_'+name]=max(errs,key=lambda x:x[name])
    (HERE/'support.json').write_text(json.dumps(clean(answer),indent=2,allow_nan=False))
if __name__=='__main__':main()
