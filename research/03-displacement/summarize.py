"""Compute storm-block intervals for the locked displacement result."""
import json
from datetime import date, timedelta
from pathlib import Path
import numpy as np

here = Path(__file__).parent
days = json.loads((here / 'daily.json').read_text())['counts']
rows = []
for i in range(28):
    d = (date(2025,12,22) + timedelta(days=i)).isoformat()
    row = np.zeros((3,5,3,3))
    if d in days:
        row = np.array([days[d][k] for k in ('base','fixed','recent')])
    rows.append(row)
blocks = np.array(rows).reshape(14,2,3,5,3,3).sum(axis=1)
rng = np.random.default_rng(42)
sample = blocks[rng.integers(0,14,(2000,14))].sum(axis=1)
with np.errstate(divide='ignore', invalid='ignore'):
    csi = sample[:,:,:,:,0] / sample[:,:,:,:,1]
weighted = .6*csi[:,:,:,0] + .4*csi[:,:,:,1]
res = {}
for i,k in enumerate(('fixed','recent'),1):
    delta = weighted[:,i,:] - weighted[:,0,:]
    res[k] = [np.nanquantile(delta[:,j],[.025,.975]).tolist() for j in range(5)]
(here/'intervals.json').write_text(json.dumps(res,indent=2))
