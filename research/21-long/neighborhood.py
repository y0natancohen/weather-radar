"""Use subpixel neighborhood contrast as a correction, with two-season shrinkage."""
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
import sys
import csv
import gzip
import json
import numpy as np

from upstream import HERE, POINT, PERIODS, HORIZONS, g

ARMS=("fresh","smooth","edge","directional")


def load(split,h,obs):
    weights=json.loads((POINT/f"{split}-design.json").read_text())["weights"]
    with gzip.open(POINT/f"{split}-features.csv.gz","rt") as stream:
        return [dict(scan=r["scan"],horizon=h,y=int(obs[g.issue_time(r["scan"])+h*g.MINUTE]>0),w=weights[r["scan"]],
                     **{k:float(r[k]) for k in ("live","growth","spatial","max5","lag5","lag5_spatial")})
                for r in csv.DictReader(stream) if int(r["scan_lead"])==h+10]


def inputs(rows):
    growth=g.base(rows,"finalist")
    anchor=g.base(rows,"reference") if rows[0]["horizon"]==60 else growth
    mean=g.base([dict(r,growth=r["spatial"]) for r in rows],"finalist")
    # The smoothed maximum is an upper neighbor estimate, not a point forecast.
    peak=g.base([dict(r,growth=r["max5"]) for r in rows],"finalist")
    rise=np.array([r["spatial"]>r["lag5_spatial"] for r in rows])
    margin=peak-mean
    return anchor,{"fresh":np.zeros((len(rows),1)),"smooth":(mean-growth)[:,None],
                   "edge":margin[:,None],"directional":np.column_stack((margin*rise,margin*(~rise)))}


def fit(rows,p,x):
    w=np.array([r["w"] for r in rows],float); w/=w.sum()
    e=np.array([r["y"] for r in rows])-p
    # The directional columns are disjoint, giving independent ridge solutions.
    return np.clip((x.T@(w*e))/((x*x).T@w+1e-5),-1.,1.).tolist()


def pred(p,x,b):
    return np.clip(p+x@b,1e-6,1-1e-6)


def score(rows,model,obs):
    p,variants=inputs(rows)
    q=pred(p,variants[model["arm"]],model["coeff"])
    forecasts=dict(growth=g.base(rows,"finalist"),live=g.base(rows,"reference"),challenger=q)
    return g.evaluate(rows,forecasts,np.ones(len(rows),bool),obs),forecasts


def inland_fields(job):
    from predictors import cv2, features, radar_image
    scan,paths,x,y=job
    cv2.setNumThreads(1)
    frames=[radar_image(p) for p in paths]
    if any(f is None for f in frames): raise ValueError(f"Unsupported frame for {scan}")
    if not any(m.any() for m,_ in frames):
        return (0.,)*6
    patch=features(frames,(7,8))
    cur,prev=patch["combined"][1],patch["combined"][0]
    return (float(patch["live"][1,y,x]),float(cur[y,x]),float(prev[y,x]),float(cur[y-1:y+2,x-1:x+2].mean()),
            float(cur[y-2:y+3,x-2:x+3].max()),float(prev[y-1:y+2,x-1:x+2].mean()))


def inland_transfer(model):
    import second_station as station
    from predictors import index_images, RADAR_FOLDERS, ENRICHED, input_stamps
    files=index_images((*RADAR_FOLDERS,*ENRICHED,POINT/"cache/radar",POINT/"cache/replication/radar"))
    obs=station.inland_observations(station.SPLITS)
    original=json.loads((POINT/"second-station.json").read_text())
    outputs={}; parts=[]
    for split in station.SPLITS:
        weights=json.loads((POINT/f"{split}-design.json").read_text())["weights"]
        scans=sorted(json.loads((POINT/f"{split}-supported.json").read_text()))
        jobs=[(s,[files[t] for t in input_stamps(s)],station.X,station.Y) for s in scans]
        with ProcessPoolExecutor(4) as pool: extracted=list(pool.map(inland_fields,jobs,chunksize=12))
        rows=[]
        for scan,features in zip(scans,extracted,strict=True):
            t=g.issue_time(scan)+30*g.MINUTE
            if t in obs:
                rows.append(dict(scan=scan,horizon=30,y=int(obs[t]>0),w=weights[scan],
                    **dict(zip(("live","growth","lag5","spatial","max5","lag5_spatial"),features,strict=True))))
        metrics,p=score(rows,model,obs)
        for k,ref in (("growth","brier_finalist"),("live","brier_reference")):
            np.testing.assert_allclose(metrics["scores"][k]["brier"],original["results"][split]["10/30"][ref],atol=2e-8)
        start,end=map(datetime.fromisoformat,PERIODS[split])
        days=np.array([((g.issue_time(r["scan"])+30*g.MINUTE).astimezone(g.ZONE).date()-start.date()).days for r in rows])
        w=np.array([r["w"] for r in rows]);y=np.array([r["y"] for r in rows])
        block=np.zeros((((end-start).days+1)//2,4))
        np.add.at(block,days//2,np.column_stack((w,*[w*(p[k]-y)**2 for k in ("growth","live","challenger")])))
        gains=g.gain_intervals([block])
        metrics.update(gain_vs_growth=gains["reference"],gain_vs_live=gains["climatology"])
        outputs[split]=metrics
        parts.append((rows,p,block))
    rows=parts[0][0]+parts[1][0]
    p={k:np.concatenate([m[k] for _,m,_ in parts]) for k in parts[0][1]}
    result=g.evaluate(rows,p,np.ones(len(rows),bool),obs)
    gains=g.gain_intervals([b for _,_,b in parts])
    result.update(gain_vs_growth=gains["reference"],gain_vs_live=gains["climatology"])
    outputs["pooled"]=result
    return outputs


def main():
    obs=g.load_minutes(POINT/"cache/gauge")
    locked={}
    for h in HORIZONS:
        dev=[load(s,h,obs) for s in ("train_old","train")]
        data=[inputs(rows) for rows in dev]
        cross={}
        for arm in ARMS:
            gains=[]
            for i in (0,1):
                p,x=data[i]; other,xx=data[1-i]
                b=fit(dev[i],p,x[arm])
                gains.append(1-g.brier(dev[1-i],pred(other,xx[arm],b))/g.brier(dev[1-i],other))
            cross[arm]=gains
        arm=max(ARMS,key=lambda a:min(cross[a]))
        # Require both seasons to support the correction's sign and conservative magnitude.
        b1,b2=[np.array(fit(r,p,x[arm])) for r,(p,x) in zip(dev,data)]
        stable=np.where(b1*b2>0,np.sign(b1)*np.minimum(abs(b1),abs(b2)),0.)
        locked[h]=dict(arm=arm,coeff=stable.tolist(),weights_by_season=[b1.tolist(),b2.tolist()],cross=cross)
    path=HERE/"neighborhood-lock.json"
    encoded=json.dumps(locked,indent=2)+"\n"
    if path.exists() and path.read_text()!=encoded: raise ValueError("Neighborhood lock changed")
    path.write_text(encoded)
    out={}
    parts={h:[] for h in HORIZONS}
    for split in ("selection","february","november"):
        out[split]={}
        for h in HORIZONS:
            rows=load(split,h,obs)
            result,forecasts=score(rows,locked[h],obs)
            out[split][h]=result
            if split!="selection":
                start,end=map(datetime.fromisoformat,PERIODS[split])
                days=np.array([((g.issue_time(r["scan"])+h*g.MINUTE).astimezone(g.ZONE).date()-start.date()).days for r in rows])
                w=np.array([r["w"] for r in rows]);y=np.array([r["y"] for r in rows])
                block=np.zeros((((end-start).days+1)//2,4))
                np.add.at(block,days//2,np.column_stack((w,*[w*(forecasts[k]-y)**2 for k in ("growth","live","challenger")])))
                parts[h].append((rows,forecasts,block))
    out["pooled"]={}
    for h in HORIZONS:
        bunch=parts[h]; rows=bunch[0][0]+bunch[1][0]
        p={k:np.concatenate([m[k] for _,m,_ in bunch]) for k in bunch[0][1]}
        result=g.evaluate(rows,p,np.ones(len(rows),bool),obs)
        gains=g.gain_intervals([block for _,_,block in bunch])
        result.update(gain_vs_growth=gains["reference"],gain_vs_live=gains["climatology"])
        out["pooled"][h]=result
    raw=HERE/"february-raw.csv.gz"
    if raw.exists():
        with gzip.open(raw,"rt") as stream:
            records=[r for r in csv.DictReader(stream) if r["supported"]=="1" and r["y"]!=""]
        out["dense_february"]={}
        for h in (30,60):
            rows=[dict(scan=r["scan"],horizon=h,w=1,y=int(r["y"]),
                       **{k:float(r[k]) for k in ("live","growth","spatial","max5","lag5","lag5_spatial")}) for r in records if int(r["horizon"])==h]
            out["dense_february"][h]=score(rows,locked[h],obs)[0]
    if "--inland" in sys.argv:
        out["inland30"]=inland_transfer(locked[30])
    else:
        existing=HERE/"neighborhood-scores.json"
        if existing.exists() and "inland30" in (saved:=json.loads(existing.read_text())):
            out["inland30"]=saved["inland30"]
    (HERE/"neighborhood-scores.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    print(locked)
    print({k:{h:[v["gain_vs_growth"]["brier_skill"],v["gain_vs_live"]["brier_skill"]] for h,v in a.items()} for k,a in out.items()})

if __name__=="__main__":
    main()
