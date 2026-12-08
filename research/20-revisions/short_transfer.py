"""Replay the winter-locked +5 revision at identical February/November target times."""
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
import csv
import gzip
import json
import numpy as np

import revision
import short

G=revision.trial
POINT=revision.POINT


def field(job):
    stamp,paths=job
    revision.cv2.setNumThreads(1)
    frames=[revision.radar_image(p) for p in paths]
    if any(f is None for f in frames):return stamp,None
    if not any(m.any() for m,_ in frames):return stamp,0.
    return stamp,float(revision.features(frames,(5,))["combined"][0,revision.Y,revision.X])


def score(split,obs,files,spec):
    weights=json.loads((POINT/(split+"-design.json")).read_text())["weights"]
    with gzip.open(POINT/(split+"-features.csv.gz"),"rt") as stream:
        raw=list(csv.DictReader(stream))
    at15={r["scan"]:float(r["growth"]) for r in raw if r["scan_lead"]=="25"}
    rows=[]
    for r in raw:
        if r["scan_lead"]=="15":
            t=G.issue_time(r["scan"])+5*G.MINUTE
            rows.append(dict(scan=r["scan"],horizon=5,growth=float(r["growth"]),live=float(r["live"]),
                             w=weights[r["scan"]],y=int(obs[t]>0)))
    start,end=map(datetime.fromisoformat,revision.PERIODS[split])
    needed=[]
    for r in rows:
        target=G.issue_time(r["scan"])+5*G.MINUTE
        old=(target-25*G.MINUTE).astimezone(G.ZONE).strftime("%Y%m%d%H%M")
        if G.issue_time(old)+15*G.MINUTE!=target:raise ValueError("Offset error")
        needed.append(old)
    valid=[s for s in needed if revision.input_stamps(s) and revision.input_stamps(s)[0]>=start.strftime("%Y%m%d%H%M")]
    archived=set(valid)&set(at15)
    todo=[s for s in valid if s not in at15 and all(k in files for k in revision.input_stamps(s))]
    check=sorted((s for s in archived if all(k in files for k in revision.input_stamps(s))),key=lambda s:-at15[s])[:3]
    jobs=[(s,[files[t] for t in revision.input_stamps(s)]) for s in todo+check]
    with ProcessPoolExecutor(4) as pool:
        rebuilt=dict(pool.map(field,jobs,chunksize=10))
    if not check:raise ValueError("No canonical radar comparison")
    np.testing.assert_allclose([rebuilt[s] for s in check],[at15[s] for s in check],rtol=1e-6,atol=2e-7)
    at15.update(rebuilt)
    ok=np.array([s in valid and at15.get(s) is not None for s in needed])
    p=G.base(rows,"finalist")
    live=G.base(rows,"reference")
    old=p.copy()
    old[ok]=G.base([dict(horizon=15,growth=at15[s]) for s,k in zip(needed,ok) if k],"finalist")
    q=short.apply(spec["arm"],p,old-p,spec["weights"])
    metrics=G.evaluate(rows,dict(growth=p,live=live,challenger=q),ok,obs)
    y=np.array([r["y"] for r in rows]);w=np.array([r["w"] for r in rows])
    days=[(G.issue_time(r["scan"])+5*G.MINUTE).astimezone(G.ZONE).date() for r in rows]
    sums=np.column_stack([w,w*(p-y)**2,w*(live-y)**2,w*(q-y)**2])
    blocks=np.zeros((((end-start).days+1)//2,4))
    np.add.at(blocks,[(day-start.date()).days//2 for day in days],sums)
    metric=G.gain_intervals([blocks]); metrics.update(gain_vs_growth=metric["reference"],gain_vs_live=metric["climatology"])
    metrics.update(prior_wet=int((ok & (y==1)).sum()),prior_dry=int((ok & (y==0)).sum()),n_changed=int(np.sum(abs(q-p)>1e-12)),
                   comparison_scans=check,reconstructed=len(todo),precomputed=len(archived))
    return metrics,blocks


if __name__=="__main__":
    spec=json.loads((short.HERE/"short-lock.json").read_text())["5"]["winner"]
    if spec["offset"]!=5:raise ValueError("Frozen older horizon differs")
    dirs=[*revision.RADAR_FOLDERS,*revision.ENRICHED,POINT/"cache/radar",POINT/"cache/replication/radar",*sorted(short.HERE.parent.glob("*/cache/radar"))]
    files=revision.index_images(dirs)
    obs=G.load_minutes(POINT/"cache/gauge")
    out={}
    strata=[]
    for split in ("february","november"):
        out[split],b=score(split,obs,files,spec)
        strata.append(b)
    gains=G.gain_intervals(strata);total=sum(b.sum(axis=0) for b in strata)
    out["pooled"]=dict(n=sum(m["n"] for m in out.values()),wet=sum(m["wet"] for m in out.values()),
        scores={k:dict(brier=total[i]/total[0]) for i,k in enumerate(("growth","live","challenger"),1)},
        gain_vs_growth=gains["reference"],gain_vs_live=gains["climatology"])
    (short.HERE/"short-transfer.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    print([(k,v["gain_vs_growth"]["brier_skill"]) for k,v in out.items()])
