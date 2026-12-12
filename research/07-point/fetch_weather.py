"""Fetch buffered final-panel observations and day-ahead forecasts, one request per provider at a time."""
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
import csv
import json
from pathlib import Path
import subprocess
from urllib.parse import quote, urlencode
import sys

CACHE = Path(__file__).resolve().parent / "cache/weather"
PERIODS = (("2026-01-30","2026-03-02"), ("2026-11-21","2026-12-07"))
VARS = "precipitation relative_humidity_2m pressure_msl wind_speed_10m wind_direction_10m cape cloud_cover_low".split()


def request(path, url, validate):
    if path.exists():
        validate(path.read_bytes())
        return
    raw = subprocess.check_output(["curl", "-fsSL", "--retry", "2", "--connect-timeout", "8", "--max-time", "75", url])
    validate(raw)
    tmp=path.with_suffix(".part")
    tmp.write_bytes(raw)
    tmp.replace(path)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def station():
    for a,b in PERIODS:
        key = a.replace("-","")+"0000/"+b.replace("-","")+"0000"
        url = "https://ims.gov.il/en/envista_station_all_data_time_range/178&54/Rain&RH&WS&WD&BP/"+key+"/1/W/C/M/W"
        request(CACHE/f"{a}-station.json", url, lambda data: require(len(json.loads(data)["data"]["records"]) > 0,"IMS: empty archive"))


def airport():
    for a,b in PERIODS:
        lo,hi = date.fromisoformat(a),date.fromisoformat(b)
        params=dict(station="LLBG", data="all", year1=lo.year, month1=lo.month, day1=lo.day,
                    year2=hi.year, month2=hi.month, day2=hi.day,tz="Etc/UTC",format="onlycomma",
                    latlon="no",elev="no",missing="M",trace="T",direct="no",report_type=[3,4])
        url="https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?"+urlencode(params,doseq=True)
        request(CACHE/f"{a}-airport.csv",url,lambda data: require(data.startswith(b"station,valid,") and b"\nLLBG," in data,"Missing LLBG records"))


def numerical():
    for a,b in PERIODS:
        for name,lon in (("land",34.78),("sea",34.40)):
            params=dict(latitude=32.08,longitude=lon,start_date=a,end_date=b,models="gfs_seamless",
                        hourly=",".join(k+"_previous_day1" for k in VARS),cell_selection="nearest")
            url="https://previous-runs-api.open-meteo.com/v1/forecast?"+urlencode(params)
            request(CACHE/f"{a}-{name}.json",url,lambda data: require(len(json.loads(data)["hourly"]["time"]) > 0,"GFS: empty archive"))


def profiles():
    folder = CACHE/"balloon"
    folder.mkdir(exist_ok=True)
    times = []
    for start, end in PERIODS:
        t = datetime.fromisoformat(start)
        while t < datetime.fromisoformat(end):
            times.append(t)
            t += timedelta(hours=12)

    def get(t):
        path = folder/(t.strftime("%Y%m%d%H")+".csv")
        if path.exists():
            return path.stem, "cached"
        q = urlencode(dict(datetime=t.strftime("%Y-%m-%d %H:00:00"), id="40179", src="FM35", type="TEXT:CSV"), quote_via=quote)
        url = "https://weather.uwyo.edu/wsgi/sounding?"+q
        proc = subprocess.run(["curl","-sSL","--connect-timeout","4","--max-time","12","-w","\n%{http_code}",url],capture_output=True)
        data, _, code = proc.stdout.rpartition(b"\n")
        if code in (b"403", b"429"):
            raise RuntimeError(f"Sounding provider refused request, status {code.decode()}")
        if proc.returncode or code!=b"200" or not data.startswith(b"time,longitude,latitude,pressure_hPa"):
            return path.stem, f"curl {proc.returncode}, HTTP {code.decode()}"
        path.write_bytes(data)
        return path.stem, "ok"

    with ThreadPoolExecutor(2) as pool:
        results = dict(pool.map(get, sorted(times,key=lambda t:(t.day,t.month,t.hour))))
    (folder/"availability.json").write_text(json.dumps(results,indent=2))
    print("Archived",sum(s in ("ok","cached") for s in results.values()),"of",len(times),"profiles")


def imagery():
    sys.path.insert(0,str(CACHE.parents[2]/"06-fusion/satellite"))
    import acquire
    import fields

    folder = CACHE/"imagery"
    folder.mkdir(exist_ok=True)
    acquire.CACHE = fields.CACHE = folder
    stamps = []
    for first,days in (("2026-02-01",28),("2026-11-23",14)):
        start = datetime.fromisoformat(first)
        stamps += [(start+timedelta(hours=6*i)).strftime("%Y%m%d%H%M") for i in range(days*4)]
    # The acquisition date grid is fixed without inspecting radar or gauge outcomes.
    jobs = [(s,layer) for s in stamps for layer in acquire.LAYERS]
    with ThreadPoolExecutor(4) as pool:
        statuses = list(pool.map(acquire.fetch, jobs))
    rows = [dict(stamp=s, **fields.scalar(s)) for s in stamps]
    path = CACHE/"imagery.csv"
    tmp = path.with_suffix(".part")
    with tmp.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)
    print("Archived",sum(statuses),"of",len(jobs),"satellite source images")


def image_proxies(final):
    sys.path.insert(0,str(CACHE.parents[2]/"06-fusion/satellite"))
    import cv2
    import numpy as np
    from PIL import Image
    import acquire
    import fields

    acquire.LAYERS.update(h60=("msg_fes:h60b",60),natural=("msg_fes:rgb_natural",45))
    def scalar(stamp,folder):
        row=dict(stamp=stamp,hsaf_local=None,hsaf_offshore=None,rgb_blue_contrast=None)
        path=folder/(stamp+"-h60.png")
        if path.is_file():
            with Image.open(path) as im:
                mask=(np.asarray(im.convert("RGBA"))[:,:,3]>0).astype(np.float32)
            damp=cv2.GaussianBlur(mask,(0,0),1.5)
            for key,offset in (("hsaf_local",0),("hsaf_offshore",.4)):
                row[key]=float(np.nanmean(fields.sample(damp,fields.LON-offset,fields.LAT)))
        path=folder/(stamp+"-natural.png")
        if path.is_file():
            with Image.open(path) as im:
                red,green,blue,alpha=np.asarray(im.convert("RGBA"),dtype=np.float32).transpose(2,0,1)
            contrast=(blue-green)/np.maximum(12,red+green+blue)
            contrast[alpha<255]=np.nan
            region=fields.sample(contrast,fields.LON,fields.LAT)
            good=region[np.isfinite(region)]
            if len(good):
                row["rgb_blue_contrast"]=float(good.mean())
        return row
    if final:
        folder=CACHE/"imagery"
        folder.mkdir(exist_ok=True)
        acquire.CACHE=folder
        stamps=sorted((datetime.fromisoformat(first)+timedelta(hours=6*i)).strftime("%Y%m%d%H%M")
                      for first,days in (("2026-02-01",28),("2026-11-23",14)) for i in range(days*4))
        jobs=[(s,k) for s in stamps for k in (("h60","natural") if s[8:10]=="12" else ("h60",))]
        with ThreadPoolExecutor(4) as pool:
            status=list(pool.map(acquire.fetch,jobs))
        print("Archived",sum(status),"of",len(status),"additional imagery")
    else:
        folder=acquire.CACHE
        stamps=sorted({p.stem.split("-")[0] for k in ("h60","natural") for p in folder.glob("*-"+k+".png")})
    rows=[scalar(s,folder) for s in stamps]
    path=CACHE/("cloud-rain-final.csv" if final else "cloud-rain-training.csv")
    tmp=path.with_suffix(".part")
    with tmp.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


if __name__ == "__main__":
    CACHE.mkdir(parents=True,exist_ok=True)
    if sys.argv[1:] in (["proxies-training"],["proxies-final"]):
        image_proxies(sys.argv[1]=="proxies-final")
        sys.exit()
    if sys.argv[1:] == ["imagery"]:
        imagery()
        sys.exit()
    if sys.argv[1:] == ["balloon"]:
        profiles()
        sys.exit()
    with ThreadPoolExecutor(3) as pool:
        futures=[pool.submit(f) for f in (station,airport,numerical)]
        for f in futures:
            f.result()
