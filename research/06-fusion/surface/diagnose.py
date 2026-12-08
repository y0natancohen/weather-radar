"""List every new damaging 15-minute central pixel change and every changed gauge alert."""
from study_surface import *
from gauge15 import cases,probs
from gauge import positions
from surface_truth import dataset
from scipy.special import expit

def wind_cases():
    out=[]; model=json.loads((HERE/"locked.json").read_text())
    for s in json.loads((BANK/"blind/index.json").read_text()):
        w=inputs(s)
        with np.load(BANK/"blind"/(s+".npz")) as z:
            p=z["combined"][2]
            q=field(p,w,tuple(model["winner"]),15,z["vx"][2],z["vy"][2],model["fit"])
            old=p>=.35; new=q>=.35; truth=z["truth"][2].astype(bool)
            changed=(old!=new)&CENTRAL&(new!=truth)
            if not changed.any():continue
            past=z["past"];future=z["truth"]
        for y,x in zip(*np.where(changed)):
            out.append(dict(stamp=s,grid_y=int(y),grid_x=int(x),type="new_false_alarm" if new[y,x] else "new_miss",
                before_probability=float(p[y,x]),after_probability=float(q[y,x]),radar_minus15_to_issue=past[:,y,x].tolist(),
                radar_plus5_10_15_30_60=future[:,y,x].tolist(),station_cutoff=w["source_end_fixed_UTC2"],
                coastal_wind_speed=w["coast_ws"],coastal_wind_from=w["coast_wd"],coastal_prior_30m_mm=w["coast_rain30"]))
    return out

def gauge_cases():
    folder=HERE.parent/"confirm/cache/core";stamps=json.loads((folder/"index.json").read_text())
    X,y,ts=cases(stamps,folder);lock=json.loads((HERE/"gauge15-lock.json").read_text());spec=lock["models"]
    p=probs(spec["fixed_point_035"],X);q=probs(spec[lock["probability"]],X)
    records=[]
    for name in (lock["probability"],lock["categorical"]):
        score=probs(spec[name],X);now=score>=spec[name]["threshold"]
        for i in np.flatnonzero(now!=(p>=.35)):
            records.append(dict(endpoint="Coast +11 to +15",model=name,stamp=ts[i],truth=bool(y[i]),
                previous=float(p[i]),score=float(score[i]),new_wet=bool(now[i]),station=inputs(ts[i])))
    Xs,sites,wet,v=dataset("fresh",folder,stamps)
    lock2=json.loads((HERE/"gauge-model-lock.json").read_text())
    probs2=[]
    for name in ("radar_only",lock2["winner"]):
        s=lock2["models"][name];b=np.array(s["weights"]);q=expit(b[0]+v[:,s["columns"]]@b[1:]);probs2.append((q,q>=s["threshold"]))
    a,b=probs2
    for i in np.flatnonzero(a[1]!=b[1]):
        stamp=str(Xs[i])
        records.append(dict(endpoint=f"{sites[i]} +1 to +10",model=lock2["winner"],stamp=stamp,truth=bool(wet[i]),
            previous=float(a[0][i]),score=float(b[0][i]),new_wet=bool(b[1][i]),station=inputs(stamp)))
    return records

if __name__=="__main__":
    errors=wind_cases(); ground=gauge_cases()
    dump("changed-cases.json",dict(winter_wind=errors,fresh_ground=ground))
    print("wind changes",len(errors),"ground changes",len(ground))
    for r in ground:
        print(r["stamp"],r["endpoint"],r["model"],"wet",r["truth"],"alert",r["new_wet"])
