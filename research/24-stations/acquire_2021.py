"""Acquire and reconcile a pre-specified Tel Aviv Coast winter, without fitting any model."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timedelta, timezone
import gzip
from hashlib import sha256
import io
import json
import math
import shutil
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"23-persistence"))
from reconcile import reconstruct

BASE=HERE/"work/2021"
STANDARD=timezone(timedelta(hours=2))
START=datetime(2021,1,4,tzinfo=STANDARD)
END=datetime(2021,3,1,tzinfo=STANDARD)
MIN=timedelta(minutes=1)
SOURCES={"minute":("299","envista_station_data_time_range/299/Rain_1_min"),
         "ten-minute":("178","envista_station_all_data_time_range/178/Rain")}


def acquire(job):
    channel,a,b=job
    sid,endpoint=SOURCES[channel]
    folder=BASE/channel
    folder.mkdir(exist_ok=True,parents=True)
    tag=f"{a:%Y%m%d%H%M}-{b:%Y%m%d%H%M}"
    dest=folder/f"{channel}-{tag}.json.gz"
    if not dest.exists():
        url=f"https://ims.gov.il/en/{endpoint}/{tag.replace('-', '/')}/1/W/C/M/W"
        raw=subprocess.check_output(["curl","-fsSL","--compressed","--retry","2","--connect-timeout","8","--max-time","45",url])
        rows=json.loads(raw)["data"]["records"]
        if any(r["sid"]!=sid for r in rows):raise ValueError(f"Wrong station in {dest}")
        tmp=dest.with_suffix(".part")
        tmp.write_bytes(gzip.compress(raw,mtime=0));tmp.replace(dest)
    return dest


def observations():
    out={}
    for f in sorted((BASE/"minute").glob("*.gz")):
        with gzip.open(f) as stream:rows=json.load(stream)["data"]["records"]
        for row in rows:
            t=datetime.fromisoformat(row["orig_winter_date"])
            if row["sid"]!="299" or t.second or t.microsecond or t.utcoffset()!=timedelta(hours=2):
                raise ValueError(f"Invalid station timestamp at {t}")
            mm=row["Rain_1_min"]
            if mm is None:continue
            if type(mm) not in (int,float) or not math.isfinite(mm) or mm<0 or (t in out and out[t]!=mm):
                raise ValueError(f"Invalid reported rainfall at {t}")
            out[t]=mm
    return out


def run():
    full_total=BASE/"ten-minute/total-202101040000-202103010000.json.gz"
    other_copy=HERE/"work/neighbor/2021-coast/ten-minute"/full_total.name
    if not full_total.exists() and other_copy.is_file():
        full_total.parent.mkdir(parents=True,exist_ok=True)
        temp=full_total.with_suffix(".part")
        shutil.copyfile(other_copy,temp);temp.replace(full_total)
    jobs=[]
    for i in range(8):
        a=START+timedelta(weeks=i);b=a+timedelta(weeks=1)
        # The first target minute belongs to the ten-minute total ending at the start.
        # The extra minute at the right edge covers APIs that exclude their query endpoint.
        for channel in SOURCES:
            if channel=="ten-minute" and full_total.exists():continue
            jobs.append((channel,a-10*MIN if i==0 else a,b+MIN))
    with ThreadPoolExecutor(2) as pool:list(pool.map(acquire,jobs))
    obs=observations()
    n=(END-START)//MIN
    recovered,groups=reconstruct(START-10*MIN,n+10,obs,BASE/"ten-minute")
    failed_daily=[]
    retry_dates=[]
    if groups["mismatch"]:
        totals={}
        for f in sorted((BASE/"ten-minute").glob("*.gz")):
            with gzip.open(f) as fp:
                for r in json.load(fp)["data"]["records"]:
                    if r["Rain"] not in (None,"-"):
                        t=datetime.strptime(r["date_for_sort"],"%Y%m%d%H%M").replace(tzinfo=STANDARD)
                        totals[t]=float(r["Rain"])
        days=set()
        for t,mm in totals.items():
            if START<=t<=END and abs(sum(obs.get(t-j*MIN,0.) for j in range(10))-mm)>1e-6:
                days.update(((t-9*MIN).date(),t.date()))
        retry_dates=sorted(str(d) for d in days)
        retry=[("minute",datetime.combine(d,datetime.min.time(),tzinfo=STANDARD),datetime.combine(d+timedelta(days=1),datetime.min.time(),tzinfo=STANDARD)+MIN) for d in sorted(days)]
        def extra_day(job):
            try:
                acquire(job)
            except subprocess.CalledProcessError as error:
                return {"date":job[1].date().isoformat(),"curl_exit":error.returncode}
            return None
        with ThreadPoolExecutor(2) as pool:
            failed_daily=[error for error in pool.map(extra_day,retry) if error is not None]
        obs=observations();recovered,groups=reconstruct(START-10*MIN,n+10,obs,BASE/"ten-minute")
    table=io.StringIO();w=csv.writer(table);w.writerow(("time","mm","source"))
    counts=Counter();wet_dates=set();wet=0;wet_by_phase=Counter()
    for i in range(n):
        t=START+i*MIN
        kind="reported" if t in obs else "reconciled" if t in recovered else "unknown"
        mm=recovered[t] if t in recovered else None
        w.writerow((t.isoformat(),mm,kind));counts[kind]+=1
        if mm is not None and mm>0:
            wet+=1;wet_dates.add(str(t.date()));wet_by_phase[t.minute%10]+=1
    dest=BASE/"minutes.csv.gz"
    temp=dest.with_suffix(".part");temp.write_bytes(gzip.compress(table.getvalue().encode(),mtime=0));temp.replace(dest)
    files={str(f.relative_to(BASE)):sha256(f.read_bytes()).hexdigest() for f in sorted(BASE.rglob("*.gz"))}
    result=dict(start=START.isoformat(),end_exclusive=END.isoformat(),total=n,known=n-counts["unknown"],reported=counts["reported"],
                reconciled_zero=counts["reconciled"],unknown=counts["unknown"],wet=wet,wet_dates=sorted(wet_dates),
                wet_counts_by_minute_mod_10=wet_by_phase,failed_daily_rechecks=failed_daily,requested_daily_rechecks=retry_dates,ten_minute_blocks_including_leading_boundary=groups,sha256=files)
    (HERE/"calendar-2021.json").write_text(json.dumps(result,indent=2)+"\n")
    print({k:v for k,v in result.items() if k not in ("sha256","wet_dates")},flush=True)

if __name__=="__main__":run()
