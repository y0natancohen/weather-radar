"""As-of join measured airport and radiosonde reports; all exports use local radar keys."""
import csv,json,math,re
from pathlib import Path
from datetime import datetime,timedelta,timezone
from zoneinfo import ZoneInfo
from bisect import bisect_right

HERE=Path(__file__).resolve().parent
CACHE=HERE.parents[1]/'05-sequence'/'cache'
UTC=timezone.utc
LOCAL=ZoneInfo('Asia/Jerusalem')
BLANK=('M','','T')
def num(x):
    return None if x in BLANK else float(x)
def uv(bearing,speed):
    if bearing is None or speed is None: return None,None
    b=math.radians(bearing)
    return -math.sin(b)*speed,-math.cos(b)*speed
def read_metar():
    metars={}
    for filename in ('llbg.csv','llbg_future.csv','llbg_second.csv'):
        for r in csv.DictReader((HERE/'raw'/filename).open()):
            t=datetime.strptime(r['valid'],'%Y-%m-%d %H:%M').replace(tzinfo=UTC)
            sknt=num(r['sknt']); u,v=uv(num(r['drct']),None if sknt is None else sknt*.5144444)
            # The observed weather field excludes TEMPO/NOSIG forecasts embedded in raw METAR text.
            wet=int(any(w in r['wxcodes'] for w in ('RA','DZ','SN','GR','GS')))
            pressure=num(r['alti'])
            heights=[num(r['skyl'+str(i)]) for i in range(1,5) if r['skyc'+str(i)] in ('BKN','OVC','VV') and num(r['skyl'+str(i)]) is not None]
            low_ceiling=float(min(heights)<=3000) if heights else (0. if 'CAVOK' in r['metar'] or r['skyc1']!='M' else None)
            thunder=int('TS' in r['wxcodes'])
            gust=num(r['gust'])
            metars[t]=dict(metar_u=u,metar_v=v,metar_wet=wet,metar_rh=num(r['relh']),
                          metar_pressure_hpa=None if pressure is None else pressure*33.8639,metar_low_ceiling=low_ceiling,metar_thunder=thunder,metar_gust=gust)
    return metars
def read_profiles():
    profiles={}
    for path in sorted((HERE/'raw').glob('[0-9]'*10+'.csv')):
        rows=list(csv.DictReader(path.open()))
        if not rows: continue
        t=datetime.strptime(path.stem,'%Y%m%d%H').replace(tzinfo=UTC)
        levels={}
        for press in (925,850,700):
            valid=[r for r in rows if r['pressure_hPa'].strip() and abs(float(r['pressure_hPa'])-press)<=10 and all(r[k].strip() for k in ('wind direction_degree','wind speed_m/s'))]
            if valid:
                r=min(valid,key=lambda v:abs(float(v['pressure_hPa'])-press))
                sp=float(r['wind speed_m/s']); dr=float(r['wind direction_degree'])
                if not (0<=sp<=100 and 0<=dr<=360):continue
                u,v=uv(dr,sp)
                h=r['relative humidity_%'].strip()
                levels[press]=u,v,(float(h) if h and 0<=float(h)<=100 else None)
        if 850 not in levels:continue
        u,v,h=levels[850]
        shear=math.hypot(levels[925][0]-levels[700][0],levels[925][1]-levels[700][1]) if 925 in levels and 700 in levels else None
        profiles[t]=dict(sonde_u850=u,sonde_v850=v,sonde_rh850=h,sonde_shear=shear)
        for press in (925,700):
            if press in levels:
                u,v,rh=levels[press]
                profiles[t].update({f'sonde_u{press}':u,f'sonde_v{press}':v,f'sonde_rh{press}':rh})
    return profiles
def timestamps():
    out=set()
    for s in ('dev','selection','blind','warning20','warning25'):
        out.update(json.loads((CACHE/s/'index.json').read_text()))
    for s in ('2025-10-27','2026-03-16'):
        start=datetime.fromisoformat(s)
        for i in range(1,28*4):
            out.add((start+timedelta(hours=6*i)).strftime('%Y%m%d%H%M'))
    return sorted(out)
def asof(ts,t,lag,maxage):
    i=bisect_right(ts,t-timedelta(minutes=lag))-1
    if i<0 or (t-ts[i]).total_seconds()>maxage*60:return None
    return ts[i]
def build_rows(keys,metar_lag=20,sonde_lag=210,shift_hours=0):
    met,prof=read_metar(),read_profiles()
    mts,pts=sorted(met),sorted(prof)
    rows=[]
    for key in keys:
        t=datetime.strptime(key,'%Y%m%d%H%M').replace(tzinfo=LOCAL).astimezone(UTC)-timedelta(hours=shift_hours)
        mt=asof(mts,t,metar_lag,120); st=asof(pts,t,sonde_lag,1320)
        row=dict(origin=key,metar_utc='',sonde_nominal_utc='')
        if mt is not None:
            row.update(met[mt],metar_age_min=(t-mt).total_seconds()/60,metar_utc=mt.isoformat())
            old=asof(mts,mt-timedelta(hours=3),0,60)
            if old and met[mt]['metar_pressure_hpa'] is not None and met[old]['metar_pressure_hpa'] is not None:
                row['metar_pressure_change3h']=met[mt]['metar_pressure_hpa']-met[old]['metar_pressure_hpa']
        if st:
            row.update(prof[st],sonde_age_min=(t-st).total_seconds()/60,sonde_nominal_utc=st.isoformat())
        rows.append(row)
    return rows

def main(second=False):
    if second:
        start=datetime(2026,10,12)
        stamps=[(start+timedelta(hours=3*i)).strftime('%Y%m%d%H%M') for i in range(1,42*8)]
    else:
        stamps=timestamps()
    rows=build_rows(stamps)
    dst=HERE/('signals-second.csv' if second else 'signals.csv')
    with dst.with_suffix('.tmp').open('w') as f:
        w=csv.DictWriter(f,fieldnames=['origin','metar_utc','sonde_nominal_utc','metar_age_min','sonde_age_min','metar_u','metar_v','metar_wet','metar_rh','metar_pressure_hpa','metar_pressure_change3h','sonde_u850','sonde_v850','sonde_shear','sonde_rh850','metar_low_ceiling','metar_thunder','metar_gust','sonde_u925','sonde_v925','sonde_rh925','sonde_u700','sonde_v700','sonde_rh700']);w.writeheader();w.writerows(rows)
    dst.with_suffix('.tmp').replace(dst)
    print('features',len(rows),'with sonde',sum('sonde_age_min' in r for r in rows))
if __name__=='__main__':
    import sys
    main('--second' in sys.argv)
