"""Compare a distance- and speed-dependent gate to the sign of the inland surface wind."""
import json
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(HERE))
import neighbor as n

ARMS=("unchanged","dry_toward_coast","arrival_3km","arrival_6km","arrival_12km")

def dataset(year):
    v=n.panel(year)
    raw,_=n.parse_station(year)
    # The gauge's interval center precedes the report endpoint by five minutes.
    indices=(v["local"][:,None]-50)//10-np.arange(6)
    rain=raw[indices,0];wd=raw[indices,1];ws=raw[indices,2]
    elapsed=(55+10*np.arange(6))[None,:]*60.
    speed_km=ws/1000.
    to_x=-np.sin(np.deg2rad(wd))*speed_km*elapsed
    to_y=-np.cos(np.deg2rad(wd))*speed_km*elapsed
    dy=(n.COAST[0]-n.BET_DAGAN[0])*111.195
    dx=(n.COAST[1]-n.BET_DAGAN[1])*111.195*np.cos(np.deg2rad((n.COAST[0]+n.BET_DAGAN[0])/2))
    distance=(dx-to_x)**2+(dy-to_y)**2
    good=np.isfinite(rain).all(axis=1)&np.isfinite(wd).all(axis=1)&np.isfinite(ws).all(axis=1)&v["dry"]
    for width in (3,6,12):
        weight=np.where(good[:,None],(rain>0)*np.exp(-.5*distance/width**2),0.)
        v["design"][f"arrival_{width}km"]=np.max(weight,axis=1)[:,None]
    for name,dist in (("still",dx**2+dy**2),("reverse",(dx+to_x)**2+(dy+to_y)**2)):
        weight=np.where(good[:,None],(rain>0)*np.exp(-.5*dist/12**2),0.)
        v["design"][name]=np.max(weight,axis=1)[:,None]
    return v

def main():
    dev={year:dataset(year) for year in ("2023","2024","2025")}
    validation={}
    for arm in ARMS:
        val={}
        for year,v in dev.items():
            b=n.multifit([x for k,x in dev.items() if k!=year],arm)
            q=n.multi_prediction(v,arm,b);val[year]=float(np.mean((q-v["rows"][:,-1])**2))
        validation[arm]=float(np.mean(list(val.values())))
    winner=min(ARMS,key=validation.__getitem__)
    adv=min(ARMS[2:],key=validation.__getitem__)
    model={k:n.multifit(list(dev.values()),k) for k in dict.fromkeys((winner,adv,"unchanged","dry_toward_coast"))}
    lock=dict(winner=winner,arrival=adv,coef=model,cv=validation)
    loc=n.CACHE/"transport-lock.json";encoded=json.dumps(lock,indent=2)+"\n"
    if loc.exists() and loc.read_text()!=encoded:raise ValueError("Transport lock changed")
    loc.write_text(encoded)
    parts={};out={}
    for year in ("2022","2022fall","2023fall","2026","2026fall"):
        v=dataset(year)
        ps={k:n.multi_prediction(v,k,b) for k,b in model.items()}
        parts[year]=(v["rows"],ps[adv],ps["dry_toward_coast"],ps["unchanged"])
        out[year]=n.compare([parts[year]])
    out["pooled_2022"]=n.compare([parts[k] for k in ("2022","2022fall")])
    dst=n.CACHE/"transport-scores.json";dst.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    return out

def ablate():
    lock=json.loads((n.CACHE/"transport-lock.json").read_text())
    arm=lock["arrival"];dev=[dataset(k) for k in ("2023","2024","2025")]
    control={k:n.multifit(dev,k) for k in ("still","reverse")}
    f=n.CACHE/"transport-controls-lock.json"
    encoded=json.dumps(control,indent=2)+"\n"
    if f.exists() and f.read_text()!=encoded:raise ValueError("Control fit changed")
    f.write_text(encoded)
    parts={}
    for year in ("2022","2022fall","2023fall","2026","2026fall"):
        v=dataset(year);p=n.multi_prediction(v,arm,lock["coef"][arm])
        parts[year]=(v["rows"],p,n.multi_prediction(v,"still",control["still"]),n.multi_prediction(v,"reverse",control["reverse"]))
    out={k:n.compare([v]) for k,v in parts.items()}
    out["pooled_2022"]=n.compare([parts[k] for k in ("2022","2022fall")])
    file=n.CACHE/"transport-controls.json"
    file.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")

def regional():
    """Audit the longer rain window with a matched no-station calibration."""
    ctrl=json.loads((n.CACHE/"transport-controls-lock.json").read_text())
    m=json.loads((n.CACHE/"multiyear-lock.json").read_text())
    out={};parts={}
    for year in ("2022","2022fall","2023fall","2026","2026fall"):
        v=dataset(year)
        parts[year]=(v["rows"],n.multi_prediction(v,"still",ctrl["still"]),n.multi_prediction(v,"unchanged",m["coast_only_coefficients"]),v["p"])
        out[year]=n.compare([parts[year]])
    out["pooled_2022"]=n.compare([parts[k] for k in ("2022","2022fall")])
    (n.CACHE/"regional-scores.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")

def fixed_offset():
    from scipy.special import expit,logit
    ctrl=json.loads((n.CACHE/"transport-controls-lock.json").read_text())["still"]
    out={};parts={}
    for year in ("2022","2022fall","2023fall","2026","2026fall"):
        v=dataset(year);mask=v["design"]["still"][:,0]>0;y=v["rows"][:,-1]
        q=n.multi_prediction(v,"still",ctrl);p=expit(logit(v["p"])+ctrl[0]+(~v["dry"])*ctrl[1])
        parts[year]=(v["rows"],q,p,v["p"]);m=n.compare([parts[year]])
        out[year]=dict(trigger=int(mask.sum()),wet=int(y[mask].sum()),station_effect=m["vs_old"],
                       wet_forecast_mean=float(q[mask].mean()) if mask.any() else None)
    out["pooled_2022"]=n.compare([parts[k] for k in ("2022","2022fall")])["vs_old"]
    (n.CACHE/"regional-fixed-offset.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")

if __name__=="__main__":
    main()
    ablate()
    regional()
    fixed_offset()
