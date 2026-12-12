"""Attach causal satellite fields and before/after radar sequences to all changed central decisions."""
from collections import Counter
import csv
import json

from study import dataset,HERE,BANK
import numpy as np

def main():
    freeze=json.loads((HERE/"freeze.json").read_text())
    summary={}
    with (HERE/"error-cases.csv").open("w") as out:
        writer=None
        for split in ("selection","blind"):
            ids={r["stamp"]:r for r in dataset(split,15)}
            glob=f"{split}-*-errors.json"
            for file in sorted(HERE.glob(glob)):
                family=file.name.split("-")[1];records=json.loads(file.read_text())
                counts=Counter()
                for r in records:
                    item=ids[r["stamp"]];y,x=r["y"],r["x"]
                    outcome={(1,1):"rescued_miss",(1,0):"introduced_miss",(0,1):"introduced_false_alarm",(0,0):"removed_false_alarm"}[r["truth"],r["new"]]
                    counts[outcome]+=1
                    with np.load(BANK/split/(r["stamp"]+".npz")) as z:
                        history=z["past"][:,y,x].tolist()+z["truth"][:,y,x].tolist()
                    row=dict(split=split,model=family,origin=r["stamp"],grid_row=y,grid_col=x,change=outcome,
                             radar_score=r["score"],satellite_adjustment=r["delta"],radar_minus15_minus10_minus5_now_plus5_plus10_plus15_plus30_plus60="".join(str(v) for v in history))
                    for k in ("local","upwind","west","trend","growth","water","texture"):
                        v=item[k][y,x]
                        row[k]=float(v) if np.isfinite(v) else ""
                    if writer is None:
                        writer=csv.DictWriter(out,fieldnames=list(row));writer.writeheader()
                    writer.writerow(row)
                summary[split+"_"+family]=dict(counts)
    (HERE/"error-summary.json").write_text(json.dumps(summary,indent=2))
if __name__=="__main__":main()
