"""Test delayed arrival of faint low-rank echoes on exact-minute coastal rain probabilities."""
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit

HERE = Path(__file__).resolve().parent
R = HERE.parent
sys.path.insert(0, str(R / "21-long"))
import path as trajectory

g = trajectory.g
ARMS = ("faint", "fragmented", "fringe")
SPLITS = ("train_old", "train", "selection", "february", "november")


def features():
    by_scan = {}
    for name in ("features", "replication"):
        with gzip.open(R / f"10-intensity/{name}.csv.gz", "rt") as f:
            for r in csv.DictReader(f):
                key = r["split"], r["scan"]
                if key in by_scan or r["scan_lead"] != "25":
                    raise ValueError(key)
                by_scan[key] = [float(r[col]) for col in ("live", "rank")]
    return by_scan


def panel(split, obs, by_scan):
    rows, _ = trajectory.load(split, 15, obs)
    covered, rank = np.array([by_scan[split, r["scan"]] for r in rows]).T
    if not np.allclose(covered,[r["live"] for r in rows],atol=2e-6):
        raise ValueError("Echo coverage differs from reference")
    return rows, weak_fields(rows,covered,rank)


def weak_fields(rows,covered,rank):
    strength = np.divide(rank, covered, out=np.zeros_like(rank), where=covered>0)
    # The ratio uses IMS colour ranks only where the radar sees some echo.
    faint = np.sqrt(covered) * np.exp(-np.maximum(0, strength-1)/2)
    fragmented = faint * (1-covered)
    p = g.base(rows, "finalist")
    x = dict(faint=faint, fragmented=fragmented, fringe=fragmented*np.maximum(0, 1-p/.15))
    return x


def fit(rows,x):
    y=np.array([r["y"] for r in rows]); w=np.array([r["w"] for r in rows],float); w/=w.sum()
    z=logit(g.base(rows,"finalist"))
    def loss(b):
        return np.sum(w*(expit(z+x*b)-y)**2)+.00002*b*b
    # Include endpoints exactly, including a genuinely inactive upward correction.
    opt=minimize_scalar(loss,bounds=(0,3),method="bounded")
    if not opt.success: raise ValueError(opt.message)
    return float(min((0.,opt.x,3.), key=loss))


def forecast(rows,x,b):
    p=g.base(rows,"finalist")
    return expit(logit(p)+b*x) if b else p


def diagnostics(rows,p,q,x,obs):
    isolated=[];dry=[]
    for i,r in enumerate(rows):
        t=g.issue_time(r["scan"])+15*g.MINUTE
        context=[obs.get(t+j*g.MINUTE) for j in range(-10,11) if j]
        if any(v is None or v>0 for v in context):continue
        day=t.astimezone(g.ZONE).date()
        (isolated if r["y"] else dry).append((i,day))
    pairs=[];used=set()
    for i,day in isolated:
        eligible=[j for j,d in dry if d==day and j not in used]
        if not eligible:continue
        j=min(eligible,key=lambda j:(abs(logit(p[i])-logit(p[j])),rows[j]["scan"]))
        used.add(j)
        pairs.append(dict(wet_scan=rows[i]["scan"],dry_scan=rows[j]["scan"],
                          wet_feature=float(x[i]),dry_feature=float(x[j]),
                          wet_growth=float(p[i]),dry_growth=float(p[j]),wet_challenger=float(q[i]),dry_challenger=float(q[j])))
    return dict(isolated=len(isolated),matched=len(pairs),wet_higher=sum(v["wet_feature"]>v["dry_feature"] for v in pairs),pairs=pairs)


def main():
    obs=g.load_minutes(R/"07-point/cache/gauge")
    source=features()
    old,x=panel("train_old",obs,source); new,z=panel("train",obs,source)
    dev={a:g.brier(new,forecast(new,z[a],fit(old,x[a]))) for a in ARMS}
    arm=min(ARMS,key=dev.__getitem__)
    coef=fit(old+new,np.r_[x[arm],z[arm]])
    lock=dict(arm=arm,coef=coef,dev=dev,development_growth=g.brier(new,g.base(new,"finalist")))
    dest=HERE/"lock.json"; raw=json.dumps(lock,indent=2)+"\n"
    if dest.exists() and dest.read_text()!=raw: raise ValueError("Changed lock")
    dest.write_text(raw)
    result={}
    for split in SPLITS:
        rows,xf=panel(split,obs,source); x=xf[arm]
        p=g.base(rows,"finalist"); q=forecast(rows,x,coef)
        scores=g.evaluate(rows,dict(growth=p,live=g.base(rows,"reference"),challenger=q),np.ones(len(p),bool),obs)
        scores["isolated"]=diagnostics(rows,p,q,x,obs)
        scores["changed"]=int(np.sum(np.abs(q-p)>.001))
        result[split]=scores
    (HERE/"scores.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(lock)
    for s,v in result.items():
        print(s,v["gain_vs_growth"]["brier_skill"],v["gain_vs_growth"]["skill_ci"],v["changed"],v["isolated"]["isolated"],v["isolated"]["matched"],v["isolated"]["wet_higher"])

def dense(periods):
    sys.path[:0]=[str(R/"10-intensity"),str(R/"23-persistence")]
    import extract
    obs_paths={"winter":"13-winter","january":"16-forward","march":"16-forward","february":"07-point"}
    files=extract.index_images((*extract.RADAR_FOLDERS,*extract.ENRICHED,extract.POINT/"cache/radar",
          extract.POINT/"cache/replication/radar",extract.POINT/"cache/calendar",*sorted(R.glob("*/cache/radar")),
          R/"20-revisions/work/feb-cache",R/"20-revisions/work/supplement"))
    lock=json.loads((HERE/"lock.json").read_text())
    output=HERE/"scores.json"; result=json.loads(output.read_text())
    source=features()
    by_scan={scan:item for (_,scan),item in source.items()}
    for period in periods:
        obs=g.load_minutes(cache=R/obs_paths[period]/"cache/gauge")
        with gzip.open(R/f"21-long/{period}-raw.csv.gz","rt") as f:
            raw=[r for r in csv.DictReader(f) if r["horizon"]=="30" and r.get("supported","1")=="1" and r["y"]!=""]
        rows=[]
        for r in raw:
            scan=r["scan"]
            t=g.issue_time(scan)+15*g.MINUTE
            if t in obs:
                rows.append(dict(scan=scan,horizon=15,w=1,y=int(obs[t]>0),growth=float(r["growth25"]),live=float(r["live25"])))
        file=HERE/f"features-{period}.json"
        if file.exists():
            rank=json.loads(file.read_text())
            if set(rank)!={r["scan"] for r in rows}:raise ValueError("Different radar panel")
        else:
            rank={};jobs=[]
            for row in rows:
                scan=row["scan"]
                if not row["live"]:rank[scan]=0.
                elif scan in by_scan:
                    live,rank[scan]=by_scan[scan]
                    if abs(live-row["live"])>2e-6:raise ValueError("Archived advection mismatch")
                else:jobs.append((period,scan,[files[t] for t in extract.input_stamps(scan)[-3:]]))
            live_ref={r["scan"]:r["live"] for r in rows}
            with ProcessPoolExecutor(4) as pool:
                for _,scan,_,presence,value,_ in pool.map(extract.one,jobs,chunksize=6):
                    if abs(presence-live_ref[scan])>2e-6:raise ValueError(f"Transport mismatch {scan}")
                    rank[scan]=float(value)
            file.write_text(json.dumps(rank)+"\n")
        x=weak_fields(rows,np.array([r["live"] for r in rows]),np.array([rank[r["scan"]] for r in rows]))[lock["arm"]]
        p=g.base(rows,"finalist"); q=forecast(rows,x,lock["coef"])
        v=g.evaluate(rows,dict(growth=p,live=g.base(rows,"reference"),challenger=q),np.ones(len(rows),bool),obs)
        v["changed"]=int(np.sum(np.abs(q-p)>.001));v["isolated"]=diagnostics(rows,p,q,x,obs)
        result["dense_"+period]=v
        output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
        print(period,v["n"],v["gain_vs_growth"]["brier_skill"],v["gain_vs_growth"]["skill_ci"],flush=True)

if __name__=="__main__":
    if sys.argv[1:]:dense(sys.argv[1:])
    else:
        main()
        dense(("january","march","february","winter"))
