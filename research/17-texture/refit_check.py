"""Separate the frozen texture model's refit effect from its transfer across calendars."""
import csv
import gzip
import json
import numpy as np

from model import ARMS, HERE, intensity, trial

def check():
    with gzip.open(HERE/"features.csv.gz","rt") as stream:
        data={(r["split"],r["scan"]):{k:float(r[k]) for k in ARMS["joint"]} for r in csv.DictReader(stream)}
    features=intensity.read_features()
    panels={s:[dict(r,**data[s,r["scan"]]) for r in intensity.load(s,features)] for s in ("train_old","train","selection")}
    older=intensity.fit(panels["train_old"],ARMS["joint"])
    refit=json.loads((HERE/"lock.json").read_text())["model"]
    output={}
    for name,rows in panels.items():
        base=intensity.base(rows,"finalist")
        y=np.array([r["y"] for r in rows])
        w=np.array([r["w"] for r in rows])
        arms={"older_fit":older,"combined_fit":refit}
        output[name]={}
        for k,model in arms.items():
            p=intensity.predict(rows,model)
            loss=(p-y)**2-(base-y)**2
            days=np.array([(trial.issue_time(r["scan"])+15*trial.MINUTE).astimezone(trial.ZONE).strftime("%Y%m%d") for r in rows])
            daily={d:float(np.sum(w[days==d]*loss[days==d])/w.sum()) for d in set(map(str,days))}
            output[name][k]=dict(brier=intensity.score(rows,p),skill=1-intensity.score(rows,p)/intensity.score(rows,base),
                worst_day=max(daily,key=daily.__getitem__),best_day=min(daily,key=daily.__getitem__),
                dates_worse=sum(v>1e-12 for v in daily.values()),dates_better=sum(v< -1e-12 for v in daily.values()))
    (HERE/"refit-check.json").write_text(json.dumps(output,indent=2)+"\n")

if __name__=="__main__":
    check()
