"""Verify precipitation at the station coordinate over matched 5/10-minute intervals."""
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from datetime import datetime,timedelta
import subprocess
import json
import numpy as np
from study_surface import HERE,RESEARCH,obs,as_winter,BANK,DATE
from models import pixel,CENTER,HALF_INPUT,HALF_SCORE,image_fields,UnsupportedFrame
from acquire import CACHE

def coords(lat,lon):
    x,y=pixel(lat,lon)
    return y-CENTER[1]+HALF_SCORE,x-CENTER[0]+HALF_SCORE
positions={"178":coords(32.0580,34.7588),"54":coords(32.007,34.814)}
def category(p,y):
    return "hit" if p and y else "miss" if y else "false" if p else "correct_dry"

def archived(split):
    folder=BANK/split
    hist={sid:{key:Counter() for key in ("observed_radar","forecast_radar")} for sid in positions}
    details=[]
    for stamp in json.loads((folder/"index.json").read_text()):
        with np.load(folder/(stamp+".npz")) as z:
            truth,score,cut=z["truth"],z["combined"],z["cutoff"]
        end=(as_winter(stamp)+timedelta(minutes=10)).strftime(DATE)
        for sid,(y,x) in positions.items():
            value=obs().get(sid+"/"+end,{}).get("Rain")
            if value is None:continue
            wet=float(value)>0
            radar=bool(np.any(truth[:2,y,x]))
            forecast=bool(np.any(score[:2,y,x]>=cut[:2]))
            hist[sid]["observed_radar"][category(radar,wet)]+=1
            hist[sid]["forecast_radar"][category(forecast,wet)]+=1
            if sid=="178" and wet!=radar:
                details.append({"stamp":stamp,"interval_end":end,"rain_mm":value,"radar":radar})
    return dict(confusion=hist,mismatches_coast=details)

def current():
    # Window selected from the archived web-map snapshot showing one coastal gauge tip.
    start=datetime(2026,12,7,14)
    end=start+timedelta(hours=2)
    minutes=[]
    for sid in ("299","212"):
        path=CACHE/("minute-spot-"+sid+".json")
        if not path.exists():
            url=f"https://ims.gov.il/en/envista_station_data_time_range/{sid}/Rain_1_min/202612071400/202612071601/1/W/C/M/W"
            payload=subprocess.check_output(["curl","-fsSL","--connect-timeout","4","--max-time","30","--retry","2",url])
            path.write_bytes(payload)
        minutes.extend(json.loads(path.read_text())["data"]["records"])
    gauges={(r["sid"],datetime.fromisoformat(r["orig_winter_date"]).replace(tzinfo=None)):r["Rain_1_min"] for r in minutes}
    def scan(i):
        t=start+timedelta(minutes=i)
        name=t.strftime(DATE)
        p=CACHE/(name+".png")
        if not p.exists():
            r=subprocess.run(["curl","-fLsS","--connect-timeout","3","--max-time","10","--retry","1","https://ims.gov.il/sites/default/files/ims_data/map_images/IMSRadar4GIS/IMSRadar4GIS_"+name+"_0.png"],capture_output=True)
            if r.returncode:return t,None
            p.write_bytes(r.stdout)
        try:
            a=image_fields(p)[0]
        except UnsupportedFrame:return t,None
        return t,{sid:bool(a[y+HALF_INPUT-HALF_SCORE,x+HALF_INPUT-HALF_SCORE]) for sid,(y,x) in positions.items()}
    with ThreadPoolExecutor(3) as pool:
        frames=dict(pool.map(scan,range(5,121,5)))
    report={}
    for slug,minute_id in (("178","299"),("54","212")):
        counts=Counter();rows=[]
        for ts,echoes in frames.items():
            vals=[gauges.get((minute_id,ts-timedelta(minutes=n))) for n in range(5)]
            if echoes is None or any(v is None for v in vals):continue
            gauge=sum(vals)
            counts[category(echoes[slug],gauge>0)]+=1
            rows.append({"end":ts.isoformat(),"gauge_5min_mm":gauge,"radar_endpoint":echoes[slug]})
        report[slug]=dict(counts=counts,rows=rows)
    return report
if __name__=="__main__":
    res={s:archived(s) for s in ("dev","selection","blind")}
    res["today"]=current()
    (HERE/"gauge-verification.json").write_text(json.dumps(res,indent=2))
    print({s:r["confusion"] for s,r in res.items() if s!="today"})
    print({s:r["counts"] for s,r in res["today"].items()})
