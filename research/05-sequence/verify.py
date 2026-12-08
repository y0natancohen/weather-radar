"""Score the frozen sequence model, live model, and prior research model side by side."""
from datetime import datetime
import hashlib
import json

import numpy as np
from loop import HERE,CACHE,ROOT,INPUTS,predict
from models import counts
from study import HOME,clean
from judge import compare,judge,metrics


def evaluate(split,lock):
    folder = CACHE/split
    stamps = json.loads((folder/"index.json").read_text())
    days = 28 if split == "selection" else 56
    first = datetime(2025,12,22) if split == "selection" else datetime(2024,11,10)
    daily = None
    for s in stamps:
        day = (datetime.strptime(s,"%Y%m%d%H%M")-first).days
        with np.load(folder/(s+".npz")) as z:
            mins = z["minutes"]
            arrays = {k:z[k] for k in INPUTS}
            past,truth,cutoff = z["past"],z["truth"].astype(bool),z["cutoff"]
        if daily is None:
            daily = np.zeros((3,days,len(mins),3,5))
        for i,m in enumerate(mins):
            f = {k:v[i] for k,v in arrays.items()}
            f["past"] = past
            candidate = predict(f,lock["chain"],m)
            for j,(p,th) in enumerate(((f["live"],.35),(f["combined"],cutoff[i]),(candidate,cutoff[i]))):
                daily[j,day,i] += counts(p>=th,p,truth[i],HOME)
    return dict(cases=len(stamps),minutes=mins.tolist(),metrics=clean([metrics(v) for v in daily]),days=daily.tolist())


def main():
    lock=json.loads((HERE/"locked.json").read_text())
    for k,h in lock["sha256"].items():
        if hashlib.sha256((HERE/k).read_bytes()).hexdigest()!=h:
            raise ValueError("Frozen input changed: "+k)
    results = {}
    for split in ("selection","blind","warning20","warning25"):
        obj=evaluate(split,lock)
        results[split]=obj
        (HERE/(split+"-scores.json")).write_text(json.dumps(clean(obj),allow_nan=False))
    s,b = [np.array(results[k]["days"]) for k in ("selection","blind")]
    wet_days = int(np.count_nonzero(b[0,:,2,0,2]))
    passed = results["blind"]["cases"]/223>=.8 and wet_days>=4
    official = judge(compare(s[2],s[0]),b[[2,0]],passed)
    previous = judge(compare(s[2],s[1]),b[[2,1]],passed)
    warning_ok = all(all(results[k]["metrics"][2][m][0]>=results[k]["metrics"][0][m][0] for m in ("central","weighted")) for k in ("warning20","warning25"))
    decision = dict(official=official,previous=previous,wet_days=wet_days,warning_passed=warning_ok,
                    research_winner=min(previous["selection"]["gain15"],previous["test"]["gain15"])>0,
                    live_recommendation="PROMOTE" if official["verdict"]=="PROMOTE" and warning_ok else "HOLD")
    (HERE/"verdict.json").write_text(json.dumps(clean(decision),indent=2,allow_nan=False))
    print(decision)


if __name__=="__main__":
    main()
