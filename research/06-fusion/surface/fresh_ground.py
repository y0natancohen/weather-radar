"""Evaluate the two locked coastal-gauge endpoints once on new calendar blocks."""
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from datetime import datetime,timedelta
from pathlib import Path
import hashlib,json,sys
import numpy as np
from scipy.special import expit
from study_surface import HERE,RESEARCH,BANK,DATE,as_winter,dump,obs
from gauge15 import cases,minute_rows,probs
from surface_truth import dataset,measures

ARCHIVE=HERE.parent/"confirm"
INPUT_CACHE=HERE/"cache/inputonly"
def complete_inputs(stamp):
    sys.path.insert(0,str(RESEARCH/"05-sequence"))
    from features import features,image_fields,at,HISTORY
    from prepare import LEADS
    folder=ARCHIVE/"cache"
    t=datetime.strptime(stamp,DATE)
    frames=[image_fields(folder/(k+".png")) for k in at(t,HISTORY)]
    f=features(frames,LEADS)
    np.savez_compressed(INPUT_CACHE/(stamp+".npz"),minutes=np.array(LEADS)*5,combined=f["combined"])
    return stamp

def bootstrap(ts,y,p,q,c,d):
    season=all(s.startswith("202610") or s.startswith("202611") for s in ts)
    blocks=21 if season else 28
    def group(s):
        t=datetime.strptime(s,DATE)
        if season:return (t-datetime(2026,10,12)).days//2
        autumn=t.year==2025
        origin=datetime(2025,10,27) if autumn else datetime(2026,3,16)
        return (t-origin).days//2+(0 if autumn else 14)
    bucket=np.array([group(s) for s in ts])
    rng=np.random.default_rng(42)
    brier=[];csis=[]
    for i in range(2000):
        w=np.bincount(rng.integers(0,blocks,blocks),minlength=blocks)[bucket]
        if not w.sum():continue
        brier.append(np.average((p-y)**2-(q-y)**2,weights=w))
        def csi(pred):
            den=w[pred|y].sum()
            return w[pred & y].sum()/den if den else np.nan
        delta=csi(q>=d)-csi(p>=c)
        if np.isfinite(delta):csis.append(delta)
    interval=lambda v:np.quantile(v,[.025,.975]).tolist() if v else [None,None]
    return dict(brier_gain=interval(brier),csi_gain=interval(csis),valid_csi_draws=len(csis))

def scores(stamps,folder):
    lock=json.loads((HERE/"gauge15-lock.json").read_text())
    X,y,ts=cases(stamps,folder)
    specs=lock["models"];base="fixed_point_035"
    all_results={}
    for k in dict.fromkeys((base,lock["probability"],lock["categorical"])):
        p=probs(specs[k],X);cut=specs[k]["threshold"]
        r=measures(p,y,cut)
        a=p>=cut
        r["changes_ci_vs_default"]=bootstrap(ts,y,probs(specs[base],X),p,.35,cut)
        r["false_alerts_at"]=[s for s,flag in zip(ts,a&~y) if flag];r["misses_at"]=[s for s,flag in zip(ts,~a&y) if flag]
        r["wet_at"]=[s for s,flag in zip(ts,y) if flag]
        all_results[k]=r
    repeated=dataset("fresh",folder,stamps)
    t,site,wet,X=repeated
    lock2=json.loads((HERE/"gauge-model-lock.json").read_text())
    paired={}
    for k in ("radar_only",lock2["winner"]):
        spec=lock2["models"][k];b=np.array(spec["weights"]);p=expit(b[0]+X[:,spec["columns"]]@b[1:])
        r=measures(p,wet,spec["threshold"])
        if k=="radar_only":baseline=p;cut0=spec["threshold"]
        else:r["interval"]=bootstrap(t,wet,baseline,p,cut0,spec["threshold"])
        r["by_site"]={s:measures(p[site==s],wet[site==s],spec["threshold"]) for s in ("178","54")}
        paired[k]=r
    return dict(stamps=ts,plus15_at_coast=all_results,first10_two_stations=paired)

def main():
    core=ARCHIVE/"cache/core"
    keys=json.loads((core/"index.json").read_text())
    result={"core":scores(keys,core)}
    m=json.loads((ARCHIVE/"manifest.json").read_text())
    all_keys=[s for s,fs in m["origins"].items() if all(m["frames"][k]["status"]=="ok" for k in fs[:4])]
    INPUT_CACHE.mkdir(exist_ok=True)
    for s in keys:
        dst=INPUT_CACHE/(s+".npz")
        if not dst.exists():dst.symlink_to(core/(s+".npz"))
    other=[s for s in all_keys if not (INPUT_CACHE/(s+".npz")).exists()]
    with ProcessPoolExecutor(3) as pool:list(pool.map(complete_inputs,other))
    result["all_inputs"]=scores(all_keys,INPUT_CACHE)
    # Independent gauge check: ten one-minute records sum to the station's ten-minute accumulation.
    check=[]
    for s in all_keys:
        t=as_winter(s);minute=[(t+timedelta(minutes=j)).strftime(DATE) for j in range(1,11)]
        check.append((s,minute))
    lo=min(v[0] for _,v in check);hi=max(v[-1] for _,v in check)
    data=minute_rows(lo,hi);pairs=[]
    for s,v in check:
        station=obs().get("178/"+v[-1],{}).get("Rain")
        if station is None or not all(k in data for k in v):continue
        pairs.append((s,sum(data[k] for k in v),float(station)))
    result["independent_gauge_crosscheck"]={"pairs":len(pairs),"sum_matches":sum(abs(a-b)<.001 for _,a,b in pairs),"different":[r for r in pairs if abs(r[1]-r[2])>=.001],"explicit_zero_1min_and_10min":sum(a==0 and b==0 for _,a,b in pairs),"positive_1min_and_10min":sum(a>0 and b>0 for _,a,b in pairs)}
    dump("fresh-gauge-results.json",result)
    for k,a in result.items():
        if k=="independent_gauge_crosscheck":print(k,a);continue
        print(k,len(a["stamps"]),{n:(r['wet'],r['hits'],r['misses'],r['false_alerts'],r['brier']) for n,r in a["plus15_at_coast"].items()})
if __name__=="__main__":main()
