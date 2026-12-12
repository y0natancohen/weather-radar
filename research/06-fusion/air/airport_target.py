"""Independent diagnostic: compare radar forecasts with the airport weather report at its own pixel."""
from datetime import datetime,timedelta
import json
import numpy as np
from air_study import HERE,CACHE,signals,predict,pixel,CENTER,HALF_SCORE
from signals import read_metar,LOCAL,UTC

def main():
    obs=read_metar();asof=signals();lock=json.loads((HERE/'locked.json').read_text())
    px,py=pixel(32.011,34.887)
    x,y=px-CENTER[0]+HALF_SCORE,py-CENTER[1]+HALF_SCORE
    folder=CACHE/'warning20';records=[]
    for key in json.loads((folder/'index.json').read_text()):
        issued=datetime.strptime(key,'%Y%m%d%H%M').replace(tzinfo=LOCAL)
        valid=(issued+timedelta(minutes=20)).astimezone(UTC)
        if valid not in obs:continue
        with np.load(folder/(key+'.npz')) as z:
            f={k:z[k][0] for k in ('vx','vy','blur6','blur2','combined','correction')}
            cutoff=z['cutoff'][0]
            winner=predict(f['combined'],f,asof[key],20,lock['terms'])
            records.append(dict(origin=key,weather_code_wet=bool(obs[valid]['metar_wet']),later_radar=bool(z['truth'][0,y,x]),
                          parent=bool(f['combined'][y,x]>=cutoff),candidate=bool(winner[y,x]>=cutoff)))
    metrics={}
    for field in ('later_radar','parent','candidate'):
        h=sum(int(r[field] and r['weather_code_wet']) for r in records)
        fp=sum(int(r[field] and not r['weather_code_wet']) for r in records)
        fn=sum(int(not r[field] and r['weather_code_wet']) for r in records)
        metrics[field]=dict(hits=h,misses=fn,false_alerts=fp,CSI=h/(h+fn+fp) if h+fn+fp else None)
    out=dict(matched=len(records),target_wet=sum(r['weather_code_wet'] for r in records),metrics=metrics,rows=records)
    (HERE/'airport-target.json').write_text(json.dumps(out,indent=2))
    print(out['matched'],out['target_wet'],metrics)
if __name__=='__main__':main()
