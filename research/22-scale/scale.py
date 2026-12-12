"""Test Lagrangian detail persistence for exact-minute coastal rain probabilities."""
import csv
import gzip
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "10-intensity"), str(HERE.parent / "21-long")]
import extract
from neighborhood import load, g

SPLITS = ("train_old", "train", "selection", "february", "november")
HORIZONS = (5, 10, 15, 30, 60)
ARMS = ("fixed", "observed")
offset = np.arange(-32, 33, dtype=np.float32)
XX, YY = np.meshgrid(float(extract.GRID[extract.X]) + offset, float(extract.GRID[extract.Y]) + offset)


def features(job):
    split, scan, paths, horizons = job
    cv2.setNumThreads(1)
    masks = [extract.read(p)[0] for p in paths]
    if not any(m.any() for m in masks[-2:]):
        return [(split, scan, h, 0., 0., 1.) for h in horizons]
    vx, vy = extract._flow(masks)
    x, y = XX.copy(), YY.copy()
    result = []
    for step in range(1, (max(horizons)+10)//5+1):
        dx, dy = extract._sample(vx, x, y), extract._sample(vy, x, y)
        x -= dx
        y -= dy
        h = step * 5 - 10
        if h not in horizons:
            continue
        now = extract._sample(masks[-1].astype(np.float32), x, y)
        xp = x - extract._sample(vx, x, y)
        yp = y - extract._sample(vy, x, y)
        prior = extract._sample(masks[-2].astype(np.float32), xp, yp)
        low, laglow = [cv2.GaussianBlur(field, (0, 0), 6) for field in (now, prior)]
        fine, lagfine = [cv2.GaussianBlur(field, (0, 0), 2) for field in (now, prior)]
        # Centering within the inner patch leaves 24 pixels of real Gaussian support.
        detail, lagdetail = [(a-b)[24:41, 24:41] for a, b in ((fine, low), (lagfine, laglow))]
        coherence = (2 * np.mean(detail * lagdetail) + 0.002) / (
            np.mean(detail**2 + lagdetail**2) + 0.002)
        result.append((split, scan, h, float(fine[32, 32]), float(low[32, 32]),
                       float(np.clip(coherence, 0, 1))))
    return result


def collect():
    dest = HERE / "scale-features.csv.gz"
    if not dest.exists():
        files = extract.index_images((*extract.RADAR_FOLDERS, *extract.ENRICHED, extract.POINT / "cache/radar"))
        jobs = [(split, scan, [files[t] for t in extract.input_stamps(scan)[-3:]], HORIZONS) for split in SPLITS
                for scan in json.loads((extract.POINT / f"{split}-supported.json").read_text())]
        tmp = HERE / "work" / "scale.tmp.gz"
        with ProcessPoolExecutor(5) as pool, gzip.open(tmp, "wt", newline="") as output:
            writer = csv.writer(output)
            writer.writerow(("split", "scan", "h", "fine", "broad", "coherence"))
            for rows in pool.map(features, jobs, chunksize=12):
                writer.writerows(rows)
        tmp.replace(dest)
    with gzip.open(dest, "rt") as f:
        return {(r["split"], r["scan"], int(r["h"])): [float(r[k]) for k in ("fine","broad","coherence")]
                for r in csv.DictReader(f)}


def prepare(split, h, data, obs):
    rows = load(split, h, obs)
    return predictors(rows, h, [data[split, r["scan"], h] for r in rows])


def predictors(rows, h, fields):
    fine, broad, rho = np.array(fields).T
    np.testing.assert_allclose(fine, [r["live"] for r in rows], atol=2e-6)
    steps = (h + 10) // 5
    ref = "reference" if h == 60 else "finalist"
    field = "live" if h == 60 else "growth"
    p = g.base(rows, ref)
    delta = {}
    for arm, retention in (("fixed", 2**(-steps/3)), ("observed", rho**steps)):
        adj = (1-retention) * (broad-fine)
        shifted = [dict(r, **{field: np.clip(r[field]+v, 0, 1)}) for r, v in zip(rows, adj, strict=True)]
        delta[arm] = g.base(shifted, ref) - p
    return rows, p, delta


def fit(panel, arm):
    rows, p, changes = panel
    w = np.array([r["w"] for r in rows])
    delta = changes[arm]
    return float(np.clip(w @ (delta * (np.array([r["y"] for r in rows])-p)) /
                         (w @ (delta**2) + 1e-5 * w.sum()), 0, 1))


def main():
    data = collect()
    obs = g.load_minutes(extract.POINT / "cache/gauge")
    lock = {}
    for h in HORIZONS:
        old, recent = [prepare(s,h,data,obs) for s in SPLITS[:2]]
        old_fits = {a:fit(old,a) for a in ARMS}
        val = {a:g.brier(recent[0],recent[1]+old_fits[a]*recent[2][a]) for a in ARMS}
        best = min(val,key=val.__getitem__)
        # A second development season can restrict but cannot amplify the attenuation.
        weight = min(old_fits[best],fit(recent,best)) if val[best] < g.brier(recent[0],recent[1]) else 0.
        lock[str(h)] = dict(arm=best,weight=weight,older_weights=old_fits,development_brier=val,
                            anchor_brier=g.brier(recent[0],recent[1]))
    dest = HERE / "scale-lock.json"
    if dest.exists() and lock != json.loads(dest.read_text()):
        raise ValueError("Scale fit differs from frozen lock")
    dest.write_text(json.dumps(lock,indent=2)+"\n")
    score_file = HERE / "scale-scores.json"
    scores = json.loads(score_file.read_text()) if score_file.exists() else {}
    for split in SPLITS[2:]:
        scores[split] = {}
        for h in HORIZONS:
            rows,p,changes = prepare(split,h,data,obs)
            m = lock[str(h)]
            q = p + m["weight"] * changes[m["arm"]]
            metrics = g.evaluate(rows, dict(challenger=q,live=g.base(rows,"reference"),growth=g.base(rows,"finalist")),
                                 np.ones(len(rows),bool),obs)
            metrics["changed_one_point"] = int(np.sum(np.abs(q-p)>=.01))
            y = np.array([r["y"] for r in rows])
            weights = np.array([r["w"] for r in rows])
            loss_change = (q-y)**2 - (p-y)**2
            metrics["largest_changes"] = []
            for wet in (0, 1):
                idx = np.flatnonzero(y==wet)
                if not len(idx):
                    continue
                for name, j in (("improved", idx[np.argmin(loss_change[idx])]),
                                ("worsened", idx[np.argmax(loss_change[idx])])):
                    r = rows[j]
                    metrics["largest_changes"].append(dict(kind=name, wet=wet, scan=r["scan"],
                        anchor=float(p[j]), candidate=float(q[j]), raw_fields=data[split,r["scan"],h]))
            metrics["reliability"] = []
            for low,high in zip((0,.01,.05,.2,.5),(.01,.05,.2,.5,1)):
                group = (q>=low)&(q<high)
                if group.any():
                    metrics["reliability"].append(dict(low=low,high=high,n=int(group.sum()),
                         predicted=float(np.average(q[group],weights=weights[group])),
                         observed=float(np.average(y[group],weights=weights[group]))))
            scores[split][h] = metrics
    score_file.write_text(json.dumps(scores,indent=2,allow_nan=False)+"\n")


def dense_panel(period):
    lock = json.loads((HERE / "scale-lock.json").read_text())
    with gzip.open(HERE.parent / f"21-long/{period}-raw.csv.gz","rt") as f:
        archive = [r for r in csv.DictReader(f) if r.get("supported","1")=="1" and r["horizon"]=="30"]
    inputs = {r["scan"]: extract.input_stamps(r["scan"]) for r in archive}
    horizons = HORIZONS
    if period == "february":
        cache_dir = HERE.parent/"20-revisions/work/feb-cache"
        seed = json.loads((cache_dir/"seed.json").read_text())
        paths = {k:Path(v) for k,v in seed["paths"].items()}
        paths.update({p.stem:p for p in cache_dir.glob("*.png")})
        extra = {k for stamps in inputs.values() for k in stamps[-3:]} - paths.keys()
        if extra:
            paths.update(extract.index_images((*extract.RADAR_FOLDERS,*extract.ENRICHED,
                                                extract.POINT/"cache/radar")))
        obs = g.load_minutes(extract.POINT/"cache/gauge")
    elif period in {"winter","january","march"}:
        src = HERE.parent/("15-census" if period=="winter" else "16-forward")
        paths = {k:src/"cache/radar"/(k+".png") for stamps in inputs.values() for k in stamps[-3:]}
        obs = g.load_minutes(cache=(HERE.parent/"13-winter" if period=="winter" else src)/"cache/gauge")
        horizons = (5,15,30)
    else:
        raise ValueError(period)
    jobs = [("dense",scan,[paths[t] for t in stamps[-3:]],horizons) for scan,stamps in inputs.items()]
    cache = HERE/f"work/scale-{period}.csv.gz"
    if not cache.exists():
        tmp = HERE/f"work/scale-{period}.tmp.gz"
        with ProcessPoolExecutor(5) as pool, gzip.open(tmp,"wt",newline="") as f:
            writer = csv.writer(f)
            for group in pool.map(features,jobs,chunksize=16):
                writer.writerows(group)
        tmp.replace(cache)
    with gzip.open(cache,"rt") as f:
        fields = {(scan,int(h)):list(map(float,v)) for _,scan,h,*v in csv.reader(f)}
    dest = HERE/"scale-scores.json"
    score = json.loads(dest.read_text())
    panel = "dense_"+period
    score[panel] = {}
    for h in horizons:
        rows = [dict(scan=r["scan"],horizon=h,w=1,live=float(r["live"+str(h+10)]),
                     growth=float(r["growth"+str(h+10)]),y=int(obs[g.issue_time(r["scan"])+h*g.MINUTE]>0))
                for r in archive if (g.issue_time(r["scan"])+h*g.MINUTE) in obs and
                                    (period!="february" or (g.issue_time(r["scan"])+h*g.MINUTE).astimezone(g.ZONE).month==2)]
        rows,p,changes = predictors(rows,h,[fields[r["scan"],h] for r in rows])
        m = lock[str(h)]
        q = p+m["weight"]*changes[m["arm"]]
        score[panel][str(h)] = g.evaluate(rows,dict(challenger=q,live=g.base(rows,"reference"),
            growth=g.base(rows,"finalist")),np.ones(len(rows),bool),obs)
    dest.write_text(json.dumps(score,indent=2,allow_nan=False)+"\n")


def compare_one_hour():
    import path as trajectory
    h = 60
    key = str(h)
    obs = g.load_minutes(extract.POINT/"cache/gauge")
    scale_model = json.loads((HERE/"scale-lock.json").read_text())[key]
    path_model = json.loads((HERE.parent/"21-long/path-lock.json").read_text())[key]
    dest = HERE/"scale-scores.json"
    score = json.loads(dest.read_text())
    scale_data = collect()
    comparisons = {}
    for split in (*SPLITS[2:],"dense_february"):
        if split == "dense_february":
            with gzip.open(HERE.parent / "21-long/february-raw.csv.gz","rt") as f:
                archive = [r for r in csv.DictReader(f) if r["supported"]=="1" and r["horizon"]==key and r["y"]!=""]
            with gzip.open(HERE/"work/scale-february.csv.gz","rt") as f:
                fields = {scan:list(map(float,v)) for _,scan,lead,*v in csv.reader(f) if lead==key}
            grid = (10,15,20,25,35,40,65,70)
            vectors = [trajectory.path_shape({n:(float(r["growth"+str(n)]),float(r["live"+str(n)])) for n in grid},h)
                       for r in archive]
            rows = [dict(scan=r["scan"],horizon=h,y=int(r["y"]),w=1,growth=float(r["growth"]),
                         live=float(r["live"])) for r in archive]
            x = trajectory.design(vectors)
            data = [fields[r["scan"]] for r in rows]
        else:
            rows,x = trajectory.load(split,h,obs)
            data = [scale_data[split,r["scan"],h] for r in rows]
        rows,p,changes = predictors(rows,h,data)
        scale = p+scale_model["weight"]*changes[scale_model["arm"]]
        peak = trajectory.forecast(rows,h,x[path_model["winner"]],path_model["coef"])
        m = g.evaluate(rows, dict(challenger=scale,live=peak,growth=g.base(rows,"finalist")), np.ones(len(rows),bool),obs)
        comparisons[split] = dict(n=m["n"],wet=m["wet"],gain_vs_path=m["gain_vs_live"],
                                  brier_scale=m["scores"]["challenger"]["brier"],brier_path=m["scores"]["live"]["brier"])
    score["one_hour_against_path"] = comparisons
    dest.write_text(json.dumps(score,indent=2,allow_nan=False)+"\n")


def pool_short_leads():
    from datetime import date
    periods = {"january":(date(2026,1,19),13), "february":(date(2026,2,1),28),
               "march":(date(2026,3,1),15)}
    short = (5,15,30)
    blocks = {h:[] for h in short}
    lock = json.loads((HERE/"scale-lock.json").read_text())
    dest = HERE/"scale-scores.json"
    score = json.loads(dest.read_text())
    for period,(start,days) in periods.items():
        with gzip.open(HERE.parent/f"21-long/{period}-raw.csv.gz","rt") as f:
            archive = [r for r in csv.DictReader(f) if r.get("supported","1")=="1" and r["horizon"]=="30"]
        with gzip.open(HERE/f"work/scale-{period}.csv.gz","rt") as f:
            data = {(scan,int(h)):list(map(float,v)) for _,scan,h,*v in csv.reader(f)}
        obs = g.load_minutes(cache=(extract.POINT if period=="february" else HERE.parent/"16-forward")/"cache/gauge")
        for h in short:
            rows,group = [],[]
            for r in archive:
                t = g.issue_time(r["scan"])+h*g.MINUTE
                d = (t.astimezone(g.ZONE).date()-start).days
                if t in obs and 0<=d<days:
                    rows.append(dict(scan=r["scan"],horizon=h,w=1,y=int(obs[t]>0),
                                     growth=float(r["growth"+str(h+10)]),live=float(r["live"+str(h+10)])))
                    group.append(d//2)
            rows,p,changes = predictors(rows,h,[data[r["scan"],h] for r in rows])
            m=lock[str(h)]
            q=p+m["weight"]*changes[m["arm"]]
            y=np.array([r["y"] for r in rows])
            mat=np.column_stack([np.ones(len(y)),(p-y)**2,(g.base(rows,"reference")-y)**2,(q-y)**2])
            block=np.zeros(((days+1)//2,4))
            np.add.at(block,group,mat)
            assert len(y)==score["dense_"+period][str(h)]["n"]
            blocks[h].append(block)
    score["pooled_forward"]={}
    for h in short:
        sums=np.vstack(blocks[h]).sum(axis=0)
        m=g.gain_intervals(blocks[h])
        score["pooled_forward"][str(h)]=dict(n=int(sums[0]),wet=sum(score["dense_"+s][str(h)]["wet"] for s in periods),
            wet_days=sum(score["dense_"+s][str(h)]["wet_days"] for s in periods),brier=float(sums[3]/sums[0]),
            gain_vs_growth=m["reference"], gain_vs_live=m["climatology"])
    dest.write_text(json.dumps(score,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    if sys.argv[1:] == ["dense"]:
        dense_panel("february")
        compare_one_hour()
    elif len(sys.argv)==2 and sys.argv[1] in ("january","march","winter"):
        dense_panel(sys.argv[1])
    elif sys.argv[1:] == ["pool"]:
        pool_short_leads()
    elif sys.argv[1:] == ["compare"]:
        compare_one_hour()
    else:
        main()
