"""Archive Bet Dagan WMO soundings using the Wyoming interface; four outstanding maximum."""
import concurrent.futures as cf
from datetime import datetime,timedelta
from pathlib import Path
import subprocess,urllib.parse,collections
HERE=Path(__file__).resolve().parent
RAW=HERE/"raw"
def fetch(t):
    p=RAW/(t.strftime('%Y%m%d%H')+'.csv')
    if p.exists(): return 'cached'
    query=urllib.parse.urlencode(dict(datetime=t.strftime('%Y-%m-%d %H:00:00'),id='40179',src='FM35',type='TEXT:CSV'),quote_via=urllib.parse.quote)
    url='https://weather.uwyo.edu/wsgi/sounding?'+query
    proc=subprocess.run(['curl','-sSL','--max-time','18','-w','\n%{http_code}',url],capture_output=True)
    data,_,code=proc.stdout.rpartition(b'\n')
    if code in (b'429',b'403'): raise RuntimeError('Archive refused request '+code.decode())
    if code==b'200' and data.startswith(b'time,longitude,latitude,pressure_hPa'):
        p.write_bytes(data);return 'ok'
    return 'missing:'+code.decode()
def main():
    ts=set()
    for start,end in [('2024-11-08','2025-01-05'),('2025-10-25','2026-01-19'),('2026-03-14','2026-04-13')]:
        t=datetime.fromisoformat(start)
        while t<datetime.fromisoformat(end):
            ts.add(t);t+=timedelta(hours=12)
    # Round robin across calendar periods so early transient failures don't remove a single split.
    times=sorted(ts,key=lambda t:(t.day,t.month,t.hour,t.year))
    with cf.ThreadPoolExecutor(max_workers=4) as pool:
        counts=collections.Counter()
        for i,res in enumerate(pool.map(fetch,times)):
            counts[res]+=1
            if i%30==0: print(i,counts,flush=True)
    print(counts)
if __name__=='__main__':main()
