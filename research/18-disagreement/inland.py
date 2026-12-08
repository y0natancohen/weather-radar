"""Transfer the frozen coastal disagreement mapping to another radar pixel and gauge."""
from datetime import datetime
from hashlib import sha256
import csv
import gzip
import json
import sys

import numpy as np
from dense import G, HERE, evaluate, inputs, predict

sys.modules.pop("judge")
sys.path.insert(0,str(HERE.parent))
sys.path.insert(0,str(HERE.parent/"07-point"))
import second_station as inland


def block_losses(rows,split,lock):
    p,live,features=inputs(rows)
    q=predict(lock["family"],features[lock["family"]],p,lock["coefficients"])
    start,end=map(datetime.fromisoformat,inland.PERIODS[split])
    day=[(G.issue_time(r["scan"])+15*G.MINUTE).astimezone(G.ZONE).date() for r in rows]
    w=np.array([r["w"] for r in rows]); y=np.array([r["y"] for r in rows])
    sums=np.column_stack([w,w*(p-y)**2,w*(live-y)**2,w*(q-y)**2])
    totals=np.zeros((((end-start).days+1)//2,4))
    np.add.at(totals,[(d-start.date()).days//2 for d in day],sums)
    return totals


def site_scores(panels,obs,lock):
    out={}
    for name in (*inland.SPLITS,"pooled"):
        subset=panels if name=="pooled" else {name:panels[name]}
        rows=[r for rs in subset.values() for r in rs]
        result=evaluate(rows,obs,lock)
        gains=G.gain_intervals([block_losses(rs,k,lock) for k,rs in subset.items()])
        result.update(gain_vs_growth=gains["reference"],gain_vs_live=gains["climatology"])
        out[name]=result
    return out


def run():
    lockfile=HERE/"dense-lock.json"
    lock=json.loads(lockfile.read_text())
    coast_obs=G.load_minutes(inland.HERE/"cache/gauge")
    obs,audit=inland.inland_observations(inland.SPLITS,audit=True)
    panels={}
    coast_panels={}
    inland_matched={}
    counts={}
    old=json.loads((inland.HERE/"second-station.json").read_text())
    for split in inland.SPLITS:
        radar=json.loads((inland.CACHE/(split+"-radar.json")).read_text())
        weights=json.loads((inland.HERE/(split+"-design.json")).read_text())["weights"]
        supported=json.loads((inland.HERE/(split+"-supported.json")).read_text())
        if set(radar)!=set(supported):
            raise ValueError("Radar feature coverage differs from original transfer")
        rows=[]
        for stamp,raw in sorted(radar.items()):
            f=dict(zip(inland.LEADS,raw,strict=True))
            target=G.issue_time(stamp)+15*G.MINUTE
            if target in obs:
                rows.append(dict(scan=stamp,horizon=15,w=weights[stamp],y=int(obs[target]>0),
                                 growth=f[25][1],lag5=f[20][1],live=f[25][0]))
        summary=evaluate(rows,obs,lock)
        for name,prior in (("growth","brier_finalist"),("live","brier_reference")):
            np.testing.assert_allclose(summary["scores"][name]["brier"],old["results"][split]["10/15"][prior],rtol=1e-11)
        panels[split]=rows
        coastal={}
        with gzip.open(inland.HERE/(split+"-features.csv.gz"),"rt") as stream:
            for r in csv.DictReader(stream):
                if int(r["scan_lead"])!=25:
                    continue
                stamp=r["scan"]
                target=G.issue_time(stamp)+15*G.MINUTE
                if target in coast_obs:
                    coastal[stamp]=dict(scan=stamp,horizon=15,y=int(coast_obs[target]>0),w=weights[stamp],
                                       **{k:float(r[k]) for k in ("growth","live","lag5")})
        inland_matched[split]=[r for r in rows if r["scan"] in coastal]
        coast_panels[split]=[coastal[r["scan"]] for r in inland_matched[split]]
        table=np.zeros((2,2),dtype=int)
        weighted=np.zeros((2,2),dtype=int)
        for coast,other in zip(coast_panels[split],inland_matched[split],strict=True):
            if coast["w"]!=other["w"] or coast["scan"]!=other["scan"]:
                raise ValueError("Mismatched coastal and inland origins")
            i,j=coast["y"],other["y"]
            table[i,j]+=1
            weighted[i,j]+=int(coast["w"])
        counts[split]=dict(count=table.tolist(),population_weight=weighted.tolist())
    counts["pooled"]={k:sum(np.asarray(counts[s][k]) for s in inland.SPLITS).tolist() for k in ("count","population_weight")}
    summaries=site_scores(panels,obs,lock)
    coastal_scores=site_scores(coast_panels,coast_obs,lock)
    inland_scores=site_scores(inland_matched,obs,lock)
    difference={s:{r:100*(inland_scores[s]["gain_vs_"+r]["brier_skill"]-
                         coastal_scores[s]["gain_vs_"+r]["brier_skill"]) for r in ("growth","live")}
                for s in (*inland.SPLITS,"pooled")}
    out=dict(station=inland.STATION,model_lock_sha256=sha256(lockfile.read_bytes()).hexdigest(),horizon=15,age=10,
             gauge_reconciliation=audit,results=summaries,matched=dict(coast=coastal_scores,inland=inland_scores,
                 inland_minus_coast_skill_percentage_points=difference,
                 outcome_axes="Rows are coast dry/wet; columns are inland dry/wet",outcomes=counts))
    (HERE/"inland.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    for split,m in summaries.items():
        print(split,m["n"],m["wet"],m["wet_days"],m["gain_vs_growth"]["brier_skill"],m["gain_vs_growth"]["skill_ci"],m["gain_vs_live"]["brier_skill"])


if __name__=="__main__":
    run()
