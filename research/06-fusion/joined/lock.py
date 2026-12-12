"""Freeze the best eligible model before the two confirmatory radar evaluations."""
import hashlib,json
from datetime import datetime,timezone
import numpy as np
from bank import HERE,ARCH
def main():
    rules=json.loads((HERE/"results.json").read_text())
    analogs=json.loads((HERE/"analogs.json").read_text())
    options=[]
    for r in rules:
        ref=next(x for x in rules if x["augmented"]==r["augmented"] and x["stage"]=="architecture" and x["model"]["arch"]==0)
        options.append((r,dict(kind="rules",research=r["model"],augmented=r["augmented"]),ref,r["dev_oof"]))
    for r in analogs:
        ref=next(x for x in rules if x["augmented"]==r["augmented"] and x["stage"]=="architecture" and x["model"]["arch"]==0)
        options.append((r,dict(kind="analog",research={k:r[k] for k in ("group","k")},augmented=r["augmented"]),ref,r["dev_oof"][2][0]))
    eligible=[]
    for r,model,ref,oof in options:
        d=np.subtract(r["selection"],ref["selection"])
        if d[2,1]>=0 and min(d[3,0],d[4,0])>=-.01 and oof>=ref["dev_oof"]-1e-12:
            eligible.append((r["selection"][2][0],model,r,ref))
    val,model,row,ref=max(eligible,key=lambda x:(x[0],-len(x[1]["research"].get("rules",[]))))
    paths=("multi_model.py","analogs.py","bank.py","results.json","analogs.json")
    lock=dict(model=model,selection=row["selection"],selection_reference=ref["selection"],n_choices=len(options),eligible=len(eligible),
              utc=datetime.now(timezone.utc).isoformat(),sha256={k:hashlib.sha256((HERE/k).read_bytes()).hexdigest() for k in paths})
    with (HERE/"lock.json").open("x") as f:json.dump(lock,f,indent=2)
    print(lock)
if __name__=="__main__":main()
