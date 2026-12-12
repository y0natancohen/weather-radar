"""Replay the exact-minute February archive at +30 and +60 with forecast-time inputs."""
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import csv
import gzip
import json
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
R=HERE.parent
sys.path.insert(0,str(R/"20-revisions"))
from census_score import forecast,mixture
from census_plan import BEGIN,END,MIN,stamp,cache_inventory
from tournament import predict

G=mixture.G
CACHE=R/"20-revisions/work/feb-cache"
RAW=("live","growth","lag5","spatial","max5","lag5_spatial")
H=(30,60)
LEADS=(10,15,20,25,35,40,65,70)
EXTRA=("west","east","core",*[f"{k}{h}" for h in LEADS for k in ("live","growth")])
from models import GRID


def project(paths):
    frames=[forecast.radar_image(p) for p in paths]
    if any(f is None for f in frames):
        raise ValueError(f"Unsupported validated four-scan input: {paths}")
    if not any(mask.any() for mask,_ in frames):
        return [(0.,)*(len(RAW)+len(EXTRA))]*2
    leads=tuple(v//5 for v in LEADS)
    f=forecast.features(frames,leads)
    y,x=forecast.winter.Y,forecast.winter.X
    mask,rank=frames[-1]
    gy,gx=GRID[y],GRID[x]
    extra=[mask[gy-28:gy+29,gx-80:gx-4].mean(),mask[gy-28:gy+29,gx+5:gx+81].mean(),
           (rank[gy-28:gy+29,gx-80:gx-4]>=5).mean(),
           *(f[name][j,y,x] for j in range(len(leads)) for name in ("live","combined"))]
    def sample(i):
        cur=f["combined"][i]
        last=f["combined"][i-1]
        return (f["live"][i,y,x],cur[y,x],last[y,x],cur[y-1:y+2,x-1:x+2].mean(),
                cur[y-2:y+3,x-2:x+3].max(),last[y-1:y+2,x-1:x+2].mean(),*extra)
    return [sample(leads.index(8)),sample(leads.index(14))]


def frames_for(scans):
    seed=json.loads((CACHE/"seed.json").read_text())
    paths={k:Path(p) for k,p in seed["paths"].items()}
    with (CACHE/"receipts.jsonl").open() as f:
        records=dict(json.loads(l) for l in f)
    for k,v in records.items():
        if v["status"]=="ok":
            path=CACHE/(k+".png")
            if forecast.digest(path)!=v["sha256"]:
                raise ValueError(f"Frame digest mismatch {k}")
            paths[k]=path
    needed=set().union(*scans.values())-set(seed["state"])
    extra,_,additional=cache_inventory(needed) if needed else ({},[],{})
    paths.update(additional)
    return paths,dict(Counter(extra.values()))


def main():
    obs=G.load_minutes(R/"07-point/cache/gauge")
    scans={}
    t=BEGIN+15*MIN
    while t+40*MIN<END:
        scans[stamp(t)]=tuple(stamp(t-j*MIN) for j in (15,10,5,0))
        t+=5*MIN
    paths,extra=frames_for(scans)
    supported=[s for s,keys in scans.items() if all(k in paths for k in keys)]
    with ProcessPoolExecutor(4,initializer=forecast.single_thread) as pool:
        jobs=[tuple(paths[k] for k in scans[s]) for s in supported]
        features=dict(zip(supported,pool.map(project,jobs,chunksize=16),strict=True))
    records=[]
    for s in scans:
        for i,h in enumerate(H):
            target=G.issue_time(s)+h*MIN
            if target>=END:
                continue
            r=dict(scan=s,target=target.isoformat(),horizon=h,w=1,supported=int(s in features),
                   y=int(obs[target]>0) if target in obs else None)
            if s in features:
                r.update({k:float(v) for k,v in zip(RAW+EXTRA,features[s][i],strict=True)})
            records.append(r)
    with gzip.open(R/"07-point/february-features.csv.gz","rt") as f:
        earlier={(r["scan"],int(r["scan_lead"])-10):r for r in csv.DictReader(f) if int(r["scan_lead"])-10 in H}
    original={}
    with gzip.open(R/"07-point/predictions.csv.gz","rt") as f:
        for row in csv.DictReader(f):
            if row["split"]=="february" and row["age"]=="10" and int(row["horizon"]) in H:
                original[row["scan"],int(row["horizon"]),row["model"]]=float(row["p"])
    encountered=set()
    summary={}
    for h in H:
        all_rows=[r for r in records if r["horizon"]==h]
        known=[r for r in all_rows if r["y"] is not None]
        subset=[r for r in known if r["supported"]]
        p=G.base(subset,"finalist"); q=G.base(subset,"reference")
        for r,a,b in zip(subset,p,q,strict=True):
            key=r["scan"],h
            r.update(p_growth=float(a),p_live=float(b))
            if key in earlier:
                np.testing.assert_allclose([r[k] for k in RAW],[float(earlier[key][k]) for k in RAW],atol=2e-7)
                np.testing.assert_allclose([a,b],[original[(*key,m)] for m in ("finalist","reference")],atol=2e-7)
                encountered.add(key)
        m=G.evaluate(subset,dict(growth=p,live=q,challenger=q),np.ones(len(subset),bool),obs)
        climate=json.loads((R/"07-point/lock.json").read_text())["climatology"]
        fallback=float(predict([dict(age=10,horizon=h,features={})],climate)[0])
        pp=np.array([r["p_growth"] if r["supported"] else fallback for r in known])
        qq=np.array([r["p_live"] if r["supported"] else fallback for r in known])
        mm=G.evaluate(known,dict(growth=pp,live=qq,challenger=qq),np.array([r["supported"] for r in known],bool),obs)
        summary[h]=dict(planned=len(all_rows),known=len(known),wet_all=sum(r["y"] for r in known),
                        matched_prior=sum(k[1]==h for k in encountered),paired=m,fallback=mm)
    if encountered!=set(earlier):
        raise ValueError("Earlier February forecasts absent from census")
    with gzip.open(HERE/"february-raw.csv.gz","wt",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=("scan","horizon","target","y","w","supported",*RAW,*EXTRA,"p_growth","p_live"))
        writer.writeheader()
        writer.writerows(records)
    out=dict(extra_final_frames=extra,lock_sha256=forecast.digest(R/"07-point/lock.json"),horizons=summary)
    (HERE/"february.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    for h,m in summary.items():print(h,m["planned"],m["paired"]["n"],m["paired"]["gain_vs_growth"])


if __name__=="__main__":
    main()
