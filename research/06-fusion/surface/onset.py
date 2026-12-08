"""Fit one finite onset-alert policy on the earlier IPW sample; confirm once on fall 2026."""
from pathlib import Path
from datetime import datetime,timedelta,timezone
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json,hashlib,sys
import numpy as np

from study_surface import HERE,DATE,inputs,dump
from acquire import CACHE
from gauge import positions
from gauge15 import cases,probs,minute_rows
import enriched as prior

OUT=HERE/"onset";OUT.mkdir(exist_ok=True)
NEXT=CACHE/"enriched-season"
OLD=CACHE/"enriched"
SALT="TA-gauge-onset-season-v1/"
PREFIX=("point","pooled","union")
def save(k,v):
    from study import clean
    (OUT/(k+".json")).write_text(json.dumps(clean(v),indent=2,allow_nan=False))
def load(panel):
    design,manifest,folder=(HERE/"enriched-design.json",HERE/"enriched-manifest.json",OLD) if panel=="dev" else (OUT/"design.json",OUT/"manifest.json",NEXT)
    d=json.loads(design.read_text())["origins"];keys=json.loads(manifest.read_text())["usable"]
    X,y,ts=cases(keys,folder/"targets")
    if list(ts)!=list(keys) or any(bool(d[s]["gauge_mm"])!=wet for s,wet in zip(ts,y)):raise RuntimeError("Unverified ground bin")
    y0,x0=positions['178'];older=[]
    for s in ts:
        with np.load(folder/"targets"/(s+".npz")) as z:
            j=list(z["minutes"]).index(10)
            older.append(float(z["combined"][j,y0,x0]))
    lock=json.loads((HERE/"gauge15-lock.json").read_text());m=lock["models"][lock["probability"]];p=probs(m,X)
    last=None;onset=set()
    for s,r in sorted(d.items()):
        if not r["gauge_mm"]:continue
        t=datetime.strptime(s,DATE).replace(tzinfo=prior.TZ).astimezone(timezone.utc)
        if last is None or t-last>timedelta(minutes=30):onset.add(s)
        last=t
    return dict(X=X,y=y,ts=np.array(ts),older=np.array(older),p=p,threshold=m["threshold"],first=np.array([s in onset for s in ts]),all_first=len(onset),
                dry_gauge=np.array([inputs(s)["coast_rain30"]<.1 for s in ts]),w=np.where(y,1.,30.))
def rules():
    yield from PREFIX
    yield 'dry_rescue'
    for delta in (0,.05,.15):
        for k in ('rising_rescue','dry_or_rising','dry_and_rising'):
            yield f"{k}:{delta}"
        for floor in (.25,.30):
            for border in (.5,.7):
                yield f"upstream:{delta}:{floor}:{border}"
    for border in (.5,.7):
        yield f"suppress:{border}"
def prediction(name,a):
    x=a["X"]; point=x[:,0]>=.35; pooled=a["p"]>=a["threshold"]
    parts=name.split(":");k=parts[0];dry=a["dry_gauge"];change=x[:,0]-a["older"]
    if k=="point":return point
    if k=="pooled":return pooled
    if k=="union":return point|pooled
    if k=="dry_rescue":return pooled|(point&dry)
    delta=float(parts[1]);rising=change>=delta
    if k=="rising_rescue":return pooled|(point&rising)
    if k=="dry_or_rising":return pooled|(point&(dry|rising))
    if k=="dry_and_rising":return pooled|(point&dry&rising)
    if k=="suppress":return pooled|(point&((x[:,2]>=delta)|rising))
    _,_,floor,border=parts
    return pooled|point|((x[:,0]>=float(floor))&(x[:,2]>=float(border))&rising)
def count(a,p,weights=None):
    y=a['y'];w=a["w"] if weights is None else weights
    h=w[p&y].sum();f=w[p&~y].sum();m=w[~p&y].sum()
    first=a["first"];ongoing=y&~first
    def ratio(num,den):return float(num/den) if den>0 else None
    return dict(csi=ratio(h,h+m+f),precision=ratio(h,h+f),recall=ratio(h,h+m),
                first_recall=ratio(w[p&first].sum(),w[first].sum()),ongoing_recall=ratio(w[p&ongoing].sum(),w[ongoing].sum()),
                hits=float(h),FP_weighted=float(f),misses=float(m),fp_sample=int((p&~y).sum()),first_hits=int((p&first).sum()),first_total=int(first.sum()))
def rank(a):
    vals=[]
    for idx,name in enumerate(rules()):
        pred=prediction(name,a);r=count(a,pred)
        blocks=[]
        for y in ['2025','2026']:
            ix=np.char.startswith(a["ts"],y)
            blocks.append(count(a,pred,a["w"]*ix)["csi"])
        vals.append((name,r,blocks,idx))
    ref=vals[0][1]
    good=[v for v in vals if v[0]!="point" and v[1]['first_hits']>=ref['first_hits'] and v[1]['hits']>=ref['hits'] and v[1]['fp_sample']<=ref['fp_sample']+1]
    winner=max(good,key=lambda v:(v[1]['csi'],-v[3])) if good else vals[0]
    return winner,vals
def fit():
    a=load("dev");winner,vals=rank(a);save("development",dict(arms={n:dict(metrics=r,block_csi=b) for n,r,b,_ in vals}))
    (OUT/"lock.json").write_text(json.dumps(dict(rule=winner[0],gate=winner[1],salt=SALT,base_lock=hashlib.sha256((HERE/"gauge15-lock.json").read_bytes()).hexdigest()),indent=2))
    print("Locked",winner,flush=True)
def design():
    if not (OUT/"lock.json").exists():raise ValueError("No lock")
    local=datetime(2026,10,12,tzinfo=prior.TZ)
    start=local.astimezone(timezone.utc);end=(local+timedelta(days=42)).astimezone(timezone.utc)
    t=start+timedelta(minutes=15);data=minute_rows(prior.clock(start),prior.clock(end));tot=Counter();d={}
    while t+timedelta(minutes=15)<end:
        hist=[t+timedelta(minutes=j) for j in (-15,-10,-5,0)]
        stamp=prior.label(t)
        ambiguous=any(a.astimezone(prior.TZ).replace(fold=0).utcoffset()!=a.astimezone(prior.TZ).replace(fold=1).utcoffset() for a in hist)
        if ambiguous:tot["ambiguous"]+=1
        else:
            keys=[prior.clock(t+timedelta(minutes=j)) for j in range(11,16)]
            if all(k in data for k in keys):
                mm=sum(data[k] for k in keys);tag="wet" if mm else "dry";tot[tag]+=1
                if mm or int.from_bytes(hashlib.sha256((SALT+stamp).encode()).digest(),"big")*30<2**256:
                    tot["sample_"+tag]+=1
                    d[stamp]=dict(gauge_mm=mm,inputs=[prior.label(v) for v in hist])
            else:tot["missing"]+=1
        t+=timedelta(minutes=5)
    save("design",dict(origins=d,population=tot))
    print(tot,flush=True)
def collect():
    NEXT.mkdir(exist_ok=True);d=json.loads((OUT/"design.json").read_text());stamps=sorted({k for v in d["origins"].values() for k in v["inputs"]})
    prior.archive.ROOT=NEXT
    root=HERE.parent/"prospective-season";seed={}
    for k in ("manifest","supplement"):seed.update(json.loads((root/(k+".json")).read_text())["frames"])
    log=NEXT/"transfers.jsonl"
    rows=dict(json.loads(line) for line in log.read_text().splitlines()) if log.exists() else {}
    for k in set(seed)&set(stamps):
        r=seed[k]
        if r["status"]=="ok":
            source=root/"cache"/(k+".png")
            if hashlib.sha256(source.read_bytes()).hexdigest()!=r["sha256"]:raise ValueError(k)
            target=NEXT/(k+".png")
            if not target.exists():target.symlink_to(source)
        rows[k]=r
    with log.open("a",buffering=1) as out:
        for attempt in range(3):
            pending=[k for k in stamps if k not in rows or rows[k]['status'] not in ('ok','404','unsupported')]
            print("remaining",attempt,len(pending),flush=True)
            for i in range(0,len(pending),100):
                for k,r in prior.archive.transfer(pending[i:i+100]):rows[k]=r;print(json.dumps([k,r]),file=out)
    usable=[s for s,r in d["origins"].items() if all(rows[k]["status"]=="ok" for k in r["inputs"])]
    save("manifest",dict(frames=rows,usable=usable))
def build(job):
    prior.BASE=NEXT
    return prior.compute(job)
def confirm():
    m=json.loads((OUT/"manifest.json").read_text());d=json.loads((OUT/"design.json").read_text())['origins']
    folder=NEXT/"targets";folder.mkdir(exist_ok=True)
    jobs=[(s,d[s]['inputs']) for s in m['usable'] if not(folder/(s+".npz")).exists()]
    with ProcessPoolExecutor(4) as pool:list(pool.map(build,jobs,chunksize=5))
    a=load("season");k=json.loads((OUT/"lock.json").read_text())["rule"]
    diagnostic=json.loads((OUT/"diagnostic-lock.json").read_text())["arm"]
    subset=set(json.loads((HERE.parent/"prospective-season/cache/core/index.json").read_text()))
    results={}
    for mode in ("all","exclude_prior_3h"):
        if mode=="all":v=a
        else:
            ix=np.array([s not in subset for s in a["ts"]])
            v={key:(val[ix] if isinstance(val,np.ndarray) else val) for key,val in a.items()}
        group=np.array([(datetime.strptime(s,DATE)-datetime(2026,10,12)).days//2 for s in v["ts"]])
        p0=prediction("point",v);results[mode]={}
        for name in set((*PREFIX,k,diagnostic)):
            pred=prediction(name,v);r=count(v,pred);rng=np.random.default_rng(42);diff=[[],[],[]]
            for _ in range(2000):
                w=v['w']*np.bincount(rng.integers(0,21,21),minlength=21)[group]
                base=count(v,p0,w);new=count(v,pred,w)
                for j,key in enumerate(("csi","first_recall","precision")):
                    if new[key] is not None and base[key] is not None:diff[j].append(new[key]-base[key])
            r["CIs_csi_first_recall_precision"]=[np.quantile(c,[.025,.975]).tolist() if c else None for c in diff]
            r["n"]=len(v["ts"]);r["wet"]=int(v['y'].sum())
            results[mode][name]=r
    reliability={}
    for name,p in (("point",a["X"][:,0]),("pooled",a["p"])):
        bins=[]
        for lo,hi in zip([0,.05,.15,.30,.50,.75],[.05,.15,.30,.50,.75,1.000001]):
            ix=(p>=lo)&(p<hi)
            bins.append(dict(bounds=[lo,min(1,hi)],observations=int(ix.sum()),dates=len({s[:8] for s in a['ts'][ix]}),wet=int(a['y'][ix].sum()),
                             forecast=float(np.average(p[ix],weights=a['w'][ix])) if ix.any() else None,
                             observed=float(np.average(a['y'][ix],weights=a['w'][ix])) if ix.any() else None))
        reliability[name]=bins
    changed={}
    for name in set((*PREFIX,k,diagnostic)):
        p=prediction(name,a);ix=np.flatnonzero(p!=prediction("point",a))
        changed[name]=[dict(stamp=a["ts"][i],wet=bool(a['y'][i]),onset=bool(a['first'][i]),alert=bool(p[i]),prior_coast_rain30mm=inputs(str(a['ts'][i]))['coast_rain30']) for i in ix]
    pop=json.loads((OUT/"design.json").read_text())["population"]
    save("confirmation",dict(frozen=k,population=pop,models=results,reliability=reliability,all_first=a["all_first"],changed=changed))
    print(k,pop,results["all"],flush=True)
if __name__=="__main__":{"fit":fit,"design":design,"collect":collect,"confirm":confirm}[sys.argv[1]]()
