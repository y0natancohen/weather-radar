"""Compare multisource models on paired, chronological Coast peak labels."""
import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from learn import correct, losses

HERE = Path(__file__).resolve().parent
ZONE = ZoneInfo("Asia/Jerusalem")
LEADS = (15, 30, 60)
FAMILIES = {
    "core": ("core_",), "local": ("local_",), "path": ("path_",),
    "donor": ("donor_",), "wind": ("wind_",), "windgeom": ("windgeom_",),
    "radargeom": ("radargeom_",), "humidity": ("humidity_",), "pressure": ("pressure_",),
    "satstatic": ("static_",), "satpath": ("moving_",), "satq": ("ir_age", "ir_coverage"),
    "disagreement": ("disagree_",)
}


def assemble(file, destination, delayed=False):
    import surface
    import satellite
    with np.load(file, allow_pickle=False) as base:
        data = dict(base)
    starts = ("2025-01-01","2025-02-01","2025-03-01","2025-04-01","2025-11-01","2025-12-01",
              "2026-02-01","2026-11-23")
    boundaries = np.array([int(datetime.fromisoformat(s).replace(tzinfo=ZONE).timestamp()) for s in starts])
    indices = np.searchsorted(boundaries,data["issue"],side="right")-1
    if np.any(indices<0):
        raise ValueError("Forecast predates defined training blocks")
    inside = data["issue"] - boundaries[indices] >= 180*60
    data = {k:(a if k=="names" else a[inside]) for k,a in data.items()}
    values = dict(zip(data["names"].astype(str), data["X"].T, strict=True))
    for h in LEADS:
        sel = data["lead"] == h
        issue = data["issue"][sel]
        def column(name):
            return values[name][sel]
        station = surface.features(issue, lead_minutes=h, vx=column("motion_east_ms"),
                  vy=column("motion_north_ms"), lag_minutes=40 if delayed else 30)
        sat = satellite.features(issue, lead_minutes=h, vx=column("motion_x"), vy=column("motion_y"),
                                 delay_minutes=40 if delayed else 30)
        fields = {**station, **sat}
        weak = 1-np.clip(column("core_nearby"),0,1)
        fields["humidity_weak_radar"] = station["humidity_coast"]*weak
        fields["pressure_weak_radar"] = station["pressure_dagan_change60"]*weak
        fields["static_trend_weak_radar"] = sat["static_trend"]*weak
        fields["moving_trend_weak_radar"] = sat["moving_trend"]*weak
        fields["disagree_vector_distance"] = np.hypot(column("motion_east_ms")-station["wind_east_ms"],
                                                       column("motion_north_ms")-station["wind_north_ms"])
        for key, v in fields.items():
            if key not in values:
                values[key] = np.full(len(sel), np.nan)
            values[key][sel] = v
    data.update(names=np.array(list(values)), X=np.column_stack(list(values.values())))
    np.savez_compressed(destination, **data)


def groups(data):
    keys = list(data["names"].astype(str))
    return {name: [keys.index(k) for k in keys if k.startswith(prefix)]
            for name, prefix in FAMILIES.items()}


def masks(data, cols):
    x = data["X"]
    names = list(data["names"].astype(str))
    def flag(key):
        return x[:, names.index("avail_"+key)] == 1
    def finite(key):
        return np.isfinite(x[:, names.index(key)])
    def present(group):
        return np.isfinite(x[:, cols[group]]).any(1)
    return dict(core=np.ones(len(x), bool), local=present("local") & (x[:,names.index("core_gauge_missing")] == 0),
                path=present("path"), donor=flag("donor"), wind=flag("wind"), radargeom=flag("radargeom"),
                humidity=flag("humidity"), pressure=flag("pressure"), satstatic=finite("static_trend"),
                satpath=finite("moving_trend"), disagreement=present("disagreement"))


def designs():
    # Each control is fitted and scored with exactly the same source-availability gate as its challenger.
    out = {}
    def add(name, features, needs, kind="linear"):
        out[name] = (["core", *features], needs, kind)
    for name, feat, required in [
        ("1_core",[],["local"]), ("1_transition",["local"],["local"]),
        ("2_donor",["donor"],["donor","wind"]), ("2_wind",["donor","wind","windgeom"],["donor","wind"]),
        ("2_radar_control",["donor"],["donor","radargeom"]),
        ("2_radar",["donor","radargeom"],["donor","radargeom"]),
        ("3_path",["path"],["path"]), ("3_path_control",["path"],["path","disagreement"]),
        ("3_wind_path",["path","disagreement"],["path","disagreement"]),
        ("4_control",[],["satstatic"]), ("4_static",["satstatic","satq"],["satstatic"]),
        ("4_static_matched",["satstatic","satq"],["satstatic","satpath"]),
        ("4_moving",["satstatic","satq","satpath"],["satstatic","satpath"]),
        ("5_control",[],["humidity","pressure"]), ("5_humidity",["humidity"],["humidity","pressure"]),
        ("5_pressure",["pressure"],["humidity","pressure"]),
        ("5_surface",["humidity","pressure"],["humidity","pressure"])]:
        add(name, feat, required)
    families = [f for f in FAMILIES if f!="core"]
    for kind in ("linear","tree"):
        add("6_all_"+kind, families, [], kind)
        add("6_core_"+kind, [], [], kind)
        add("radar_only_"+kind, [], [], kind)
        for name, remove in dict(satellite=["satstatic","satpath","satq"], local=["local"],
               wind=["wind","windgeom","disagreement"], donors=["donor","windgeom","radargeom"],
               path=["path","radargeom","disagreement"], humidity=["humidity"], pressure=["pressure"]).items():
            add("6_without_"+name+"_"+kind,[f for f in families if f not in remove], [], kind)
    return out


def predict(data, name, spec, cols, available, train, target):
    families, needs, kind = spec
    ids = sum((cols[k] for k in families), [])
    if name.startswith("radar_only"):
        ids = [list(data["names"]).index(k) for k in ("core_growth","core_coverage","core_nearby")]
    x = data["X"][:, ids]
    lead = data["lead"]
    hcols = np.column_stack([lead==30, lead==60])
    x = np.column_stack([x, hcols])
    ok = np.logical_and.reduce([available[k] for k in needs]) if needs else available["core"].copy()
    if name.startswith("6_"):
        ok &= np.logical_or.reduce([v for k,v in available.items() if k!="core"])
    ref = data["reference"]
    valid = np.isfinite(ref).all(1)
    fit = train & data["active"] & ok & valid
    take = target & ok & valid
    pred = ref.copy()
    wet = int(np.sum(data["y"][fit] > 0))
    fitted = wet >= 5 and fit.sum() >= 50 and take.any()
    if fitted:
        if name.startswith("radar_only"):
            prior = np.bincount(data["y"][fit], minlength=5)+1
            constant = np.broadcast_to(prior/prior.sum(),ref.shape)
            pred[take] = correct(x, data["y"],constant,fit,take,kind)
        else:
            proposed = correct(x, data["y"], ref, fit, take, kind)
            pred[take] = .5*ref[take]+.5*proposed
    return pred, ok, dict(fit=int(fit.sum()), fit_wet=wet, fitted=bool(fitted))


def blocks(data):
    times = data["issue"]+60*data["lead"]
    days = np.array([datetime.fromtimestamp(int(t),ZONE).date().toordinal() for t in times])
    # Dry timestamps near a wet event stay with their storm during resampling.
    labels = -days.copy()
    for split in np.unique(data["split"]):
        keep = data["split"] == split
        wet = keep & (data["storm"] > 0)
        if not wet.any():
            continue
        seq = np.flatnonzero(wet)[np.argsort(times[wet])]
        pos = np.searchsorted(times[seq], times[keep])
        left, right = seq[np.maximum(pos-1,0)], seq[np.minimum(pos,len(seq)-1)]
        near = np.where(abs(times[keep]-times[left]) <= abs(times[keep]-times[right]),left,right)
        close = abs(times[keep]-times[near]) <= 10800
        ids = np.flatnonzero(keep)[close]
        labels[ids] = data["storm"][near[close]]
    return days, labels


def aggregation(delta, groups):
    g, inv = np.unique(groups, return_inverse=True)
    if len(g)<2:
        return None,None
    n, sums = np.bincount(inv), np.bincount(inv, weights=delta)
    indices = np.random.default_rng(4612).integers(len(g), size=(2000,len(g)))
    means = sums[indices].sum(1)/n[indices].sum(1)
    return np.quantile(means,[.025,.975]).tolist(), float(np.std(means))


def avg(a):
    return float(np.mean(a)) if len(a) else None


def score(data, pred, ok, take, days, cluster, complete):
    y, a, old = data["y"][take], data["active"][take], data["reference"][take]
    p, prev = pred[take], data["prev_y"][take]
    e, baseline = losses(p,y), losses(old,y)
    dry, wet = y==0, y>0
    wet_days = np.unique(days[(data["split"]==data["split"][take][0]) & (data["y"]>0)])
    quiet = dry & ~np.isin(days[take],wet_days)
    matched = a & ok[take]
    intervals, _ = aggregation((e-baseline)[a],cluster[take][a])
    per_storm = {str(int(k)): avg((e-baseline)[a & (cluster[take] == k)])
                 for k in np.unique(cluster[take][a]) if k > 0}
    risk = 1-p[:,0]
    return dict(storm_rps_deltas=per_storm, n=int(len(y)), active=int(a.sum()), wet=int((a&wet).sum()), matched=int(matched.sum()),
        matched_wet=int((matched&wet).sum()), matched_storms=int(len(np.unique(data["storm"][take][matched&wet]))),
        active_rps=avg(e[a]), ref_rps=avg(baseline[a]), delta95=intervals,
        matched_rps=avg(e[matched]), matched_ref=avg(baseline[matched]),
        complete_n=int((a&complete[take]).sum()), complete_rps=avg(e[a&complete[take]]),
        wet_rps=avg(e[a&wet]), wet_rps_ref=avg(baseline[a&wet]), brier=avg((risk[a]-wet[a])**2), active_dry_risk_delta=avg((old[:,0]-p[:,0])[a&dry]),
        quiet_dry_risk_delta=avg((old[:,0]-p[:,0])[quiet]), quiet_n=int(quiet.sum()),
        wet_below_half=int((a&wet&(risk<.5)).sum()),
        calibration=[[int(mask.sum()),avg(risk[mask]),avg(wet[mask])] for lo,hi in
                     [(0,.1),(.1,.3),(.3,.6),(.6,.8),(.8,1.01)] for mask in [a&(risk>=lo)&(risk<hi)]],
        strata={name:dict(n=int(mask.sum()),delta=avg((e-baseline)[mask])) for name,mask in
                dict(onset=a&wet&(prev==0),ongoing=a&wet&(prev>0),stop=a&dry&(prev>0),dry=a&dry).items()})


def error_cases(data, predictions, winners, test, cluster):
    cases = []
    names = list(data["names"])
    for h in LEADS:
        name = winners[str(h)]
        pred = predictions[name][0]
        rows = np.flatnonzero(test & data["active"] & (data["lead"]==h))
        ref,y = data["reference"][rows], data["y"][rows]
        delta = losses(pred[rows],y)-losses(ref,y)
        for wet in (True,False):
            for sign in (-1,1):
                matched = np.flatnonzero(((y>0)==wet)&(delta*sign>1e-8))
                seen = set()
                for i in matched[np.argsort(-sign*delta[matched])]:
                    idx = rows[i]
                    block = cluster[idx]
                    if block in seen:
                        continue
                    seen.add(block)
                    issue = datetime.fromtimestamp(int(data["issue"][idx]),ZONE)
                    cases.append(dict(lead=h,model=name,issue=issue.isoformat(),actual_class=int(y[i]),
                                    reference_wet=1-ref[i,0],candidate_wet=1-pred[idx,0],delta_rps=delta[i],
                                    **{k:data["X"][idx,names.index(k)] for k in
                                       ("core_growth","core_gauge15","core_gauge60","humidity_coast","pressure_dagan_change60","wind_east_ms","wind_north_ms")}))
                    if len(seen)==3:
                        break
    if cases:
        with (HERE/"error-cases.csv").open("w") as stream:
            writer = csv.DictWriter(stream,fieldnames=list(cases[0]),lineterminator="\n")
            writer.writeheader()
            writer.writerows(cases)


def run(file, split, prefix, lagged=None):
    with np.load(file) as src:
        d = dict(src)
    if lagged:
        with np.load(lagged) as delayed:
            for key in ("names","issue","lead"):
                np.testing.assert_array_equal(d[key],delayed[key])
            take = d["split"]==split
            d["X"][take] = delayed["X"][take]
    cols, specs = groups(d), designs()
    av = masks(d,cols)
    days, cluster = blocks(d)
    base = d["reference"]
    train = (d["split"]=="train") & np.isfinite(base).all(1)
    test = d["split"]==split
    selection_path = HERE/"results-selection.json" if lagged else HERE/f"{prefix}-selection.json"
    if split=="selection" and not lagged:
        times = np.unique(d["issue"][train])
        cutoff = times[3*len(times)//4]
        valid = train & (d["issue"]>=cutoff) & d["active"]
        early = train & (d["issue"]<cutoff-86400)
        dev = {}
        for kind in ("linear","tree"):
            name = "6_all_"+kind
            p,_,meta = predict(d,name,specs[name],cols,av,early,valid)
            err = losses(p[valid],d["y"][valid])
            hs = d["lead"][valid]
            weights = np.array([len(hs)/(3*np.count_nonzero(hs==h)) for h in LEADS])
            balanced = err*weights[np.searchsorted(LEADS,hs)]
            _,se = aggregation(balanced,cluster[valid])
            dev[kind] = dict(score=avg(balanced),se=se,**meta)
        best = min(dev,key=lambda k:dev[k]["score"])
        kind = "linear" if dev["linear"]["score"]<=dev[best]["score"]+(dev[best]["se"] or 0) else best
    else:
        lock = json.loads(selection_path.read_text())
        kind, dev = lock["kind"], lock["development"]
    results, paired_inputs = {}, {}
    complete = np.logical_and.reduce([av[k] for k in ("path","local","donor","wind","pressure","humidity","satstatic","satpath")])
    for name,spec in specs.items():
        if name.startswith("6_without") and not name.endswith(kind):
            continue
        p, ok, meta = predict(d,name,spec,cols,av,train,test)
        paired_inputs[name] = (p,ok)
        print(split,name,meta,flush=True)
        results[name] = dict(**meta,leads={h:score(d,p,ok,test&(d["lead"]==h),days,cluster,complete) for h in LEADS})
    p = np.where(np.isfinite(d["strength"]),d["strength"],base)
    results["strength"] = dict(leads={h:score(d,p,np.isfinite(d["strength"]).all(1),test&(d["lead"]==h),
                                              days,cluster,complete) for h in LEADS})
    comparisons = {}
    pairs = [("1_transition","1_core"),("2_wind","2_donor"),("2_radar","2_radar_control"),
             ("3_wind_path","3_path_control"),("4_static","4_control"),("4_moving","4_static_matched"),
             ("5_surface","5_pressure"),("5_surface","5_humidity"),("6_all_"+kind,"6_core_"+kind)]
    pairs.extend(("6_all_"+kind,n) for n in paired_inputs if n.startswith("6_without"))
    for name, control in pairs:
        p1,ok1 = paired_inputs[name]
        p2,ok2 = paired_inputs[control]
        by_lead = {}
        for h in LEADS:
            within = test & d["active"] & (d["lead"]==h) & ok1 & ok2
            y = d["y"][within]
            delta = losses(p1[within],y)-losses(p2[within],y)
            ci,_ = aggregation(delta,cluster[within])
            by_lead[h] = dict(n=int(len(y)),wet=int(np.sum(y>0)),mean=avg(delta),ci=ci)
        comparisons[name+" vs "+control] = by_lead
    candidates = ("1_transition","2_wind","2_radar","3_path","3_wind_path","4_static","4_moving","5_surface","6_all_"+kind)
    if split=="selection" and not lagged:
        winners = {h:min((n for n in candidates if results[n]["fitted"]),key=lambda n:results[n]["leads"][h]["active_rps"]) for h in LEADS}
    else:
        winners = lock["winners"]
    advances = {h:(winners.get(h) if h in winners else winners[str(h)]) for h in LEADS}
    for h,name in list(advances.items()):
        r = results[name]["leads"][h]
        if r["active_rps"] >= r["ref_rps"] or (split!="selection" and lock["advances"][str(h)] is None):
            advances[h] = None
    if split=="confirmation" and not lagged:
        error_cases(d,paired_inputs,winners,test,cluster)
    result = dict(kind=kind, development=dev, winners=winners, advances=advances, comparisons=comparisons, results=results)
    (HERE/f"{prefix}-{split}.json").write_text(json.dumps(result,indent=1,allow_nan=False)+"\n")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["assemble","selection","confirmation"])
    parser.add_argument("file", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--delayed", action="store_true")
    parser.add_argument("--lagged", type=Path)
    parser.add_argument("--prefix", default="results")
    args = parser.parse_args()
    if args.action=="assemble":
        assemble(args.file,args.output,args.delayed)
    else:
        run(args.file,args.action,args.prefix,args.lagged)
