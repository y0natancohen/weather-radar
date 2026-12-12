"""Evaluate one frozen finalist on both independent calendar panels with error histories."""
import csv,gzip,hashlib,json,sys
from datetime import datetime
import numpy as np
from bank import HERE,DIRS,fields,counts,CENTRAL,HOME,ARCH
from multi_model import environment,read_tables,shifts,load
from analogs import scene,vector,infer
from judge import compare,judge,metrics
from study import clean

def source_for(key):
    g=key.split("/")[0]
    if g.startswith("nwp"):return ["nwp"]
    if g in ("gauge","wind_pressure"):return ["surface"]
    if g=="interaction":
        return {"interaction/radar_nwp":["nwp"],"interaction/radar_gauge":["surface"],"interaction/coast_cloud":["satellite","surface"],
                "interaction/cloud_shear":["satellite","sounding"],"interaction/ground_upper_rh":["metar","sounding"]}[key]
    return [g]
def dayno(split,t):
    t=datetime.strptime(t,"%Y%m%d%H%M")
    if split=="replication":return (t-datetime(2024,11,10)).days
    if split=="selection":return (t-datetime(2025,12,22)).days
    if split.startswith("second"):return (t-datetime(2026,10,12)).days
    if t.year==2025:return (t-datetime(2025,10,27)).days
    return 28+(t-datetime(2026,3,16)).days
def read_z(s,stamp):
    with np.load(DIRS[s]/(stamp+".npz")) as file:
        return {k:file[k] for k in file}
def run(split,lock,tables):
    names=json.loads((DIRS[split]/"index.json").read_text())
    def radar_scene(key):
        with np.load(DIRS[split]/(key+".npz")) as f:
            a=f["past"]
            return [a[-1].mean(),a[-1,CENTRAL].mean(),a[-1].mean()-a[0].mean(),f["blur1"][0].std()]
    scenes=np.array([radar_scene(t) for t in names])
    env=environment(names,scenes,tables)
    model=lock["model"]
    skips=["none","surface","metar","sounding","satellite","lightning","nwp"]
    allnames=["live","previous","candidate"]+["without_"+s for s in skips[1:]]
    adj={}
    if model["kind"]=="analog":
        training=["dev","replication"] if model["augmented"] else ["dev"]
        train,te,times,_=load(training,tables)
    for skip in skips:
        ve={k:(np.full(len(names),np.nan) if skip in source_for(k) else a) for k,a in env.items()}
        if model["kind"]=="rules":
            ar=model["research"]["arch"];adj[skip]=shifts(model["research"],ve,len(names))
        else:
            ar=0; g=model["research"]["group"]
            adj[skip]=infer(vector(g,te,scene(training)),times,train,vector(g,ve,scenes),model["research"]["k"])
    counts_day=None
    diagnostics=[]
    gz=HERE/(split+"-changed-pixels.csv.gz")
    with gzip.open(gz,"wt",newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(["origin","lead","row","column","change","baseline_score","candidate_score","past_wet_bits_old_to_new","verification_sequence"])
        for j,t in enumerate(names):
            z=read_z(split,t);minutes=z["minutes"]
            if counts_day is None:
                duration=28 if split=="selection" else 42 if split.startswith("second") else 56
                counts_day=np.zeros((len(allnames),duration,len(minutes),3,5))
            case=dict(origin=t,scene=scenes[j].tolist(),features={k:(float(v[j]) if np.isfinite(v[j]) else None) for k,v in env.items()},leads={})
            for i,m in enumerate(minutes):
                y=z["truth"][i].astype(bool);cut=z["cutoff"][i];prev=z["combined"][i]
                s_live=z["live"][i];both=[(s_live,s_live>=.35),(prev,prev>=cut)]
                predictions={}
                for skip in skips:
                    # Reuse the field when removal only changes the external cutoff.
                    feature_skip=skip if skip in ("surface","lightning","sounding","nwp") else "none"
                    if feature_skip not in predictions:
                        f=fields(z,i,t,() if feature_skip=="none" else (feature_skip,))[ar]
                        predictions[feature_skip]=f
                    f=predictions[feature_skip]
                    raw=adj[skip][j]
                    off=0 if m<=10 else int(np.rint(.5*raw)) if m>=60 else raw
                    threshold=np.float32(float(cut)+off*.005)
                    both.append((np.clip(f-np.float32(off*.005),0,1),f>=threshold))
                for n,(score,decision) in enumerate(both):
                    counts_day[n,dayno(split,t),i]+=counts(decision,score,y,HOME)
                old,new=both[1][1],both[2][1]
                changed=old!=new
                # Record every changed pixel; four mutually exclusive outcomes recover all newly problematic cases.
                cats=np.where(y,np.where(new,"recovered_miss","new_miss"),np.where(new,"new_false_alarm","removed_false_alarm"))
                summary={}
                for cat in ("new_miss","new_false_alarm","recovered_miss","removed_false_alarm"):
                    mask=changed & (cats==cat);summary[cat]=[int(mask.sum()),int((mask&CENTRAL).sum()),int(mask[HOME])]
                case["leads"][str(m)]=summary
                for yy,xx in np.argwhere(changed):
                    writer.writerow([t,m,yy,xx,cats[yy,xx],round(float(prev[yy,xx]),4),round(float(both[2][0][yy,xx]),4),
                                     "".join(map(str,z["past"][:,yy,xx])),"".join(map(str,z["truth"][:,yy,xx]))])
            diagnostics.append(case)
    scores={n:metrics(a) for n,a in zip(allnames,counts_day)}
    day_out=HERE/(split+"-days.npz");np.savez_compressed(day_out,counts=counts_day,names=allnames)
    (HERE/(split+"-cases.json")).write_text(json.dumps(clean(diagnostics),allow_nan=False))
    return dict(cases=len(names),minutes=minutes.tolist(),scores=clean(scores),wet_days=int((counts_day[0,:,list(minutes).index(15) if 15 in minutes else 0,0,2]>0).sum()))
def main():
    lock=json.loads((HERE/"lock.json").read_text())
    for k,sha in lock["sha256"].items():
        if hashlib.sha256((HERE/k).read_bytes()).hexdigest()!=sha:raise ValueError(k)
    tables=read_tables()
    out={}
    for split in sys.argv[1:]:
        out[split]=run(split,lock,tables)
        (HERE/(split+"-eval.json")).write_text(json.dumps(out[split],indent=1))
        print(split,out[split]["cases"],out[split]["scores"]["candidate"]["weighted"],flush=True)
if __name__=="__main__":main()
