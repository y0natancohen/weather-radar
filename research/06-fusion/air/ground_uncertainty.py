"""Reconstruct day-block uncertainty for frozen airport ground alert without parameter fitting."""
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime,timedelta
import json
import numpy as np
from airport_forecast import CACHE,HERE,ROOT,DATA,LOCAL,UTC,PARAM,project,read_metar,signals

def main():
    lock=json.load((HERE/'ground-forecast-lock.json').open())['winner']
    mode,a,c=lock.split('-');alpha=float(a);cut=float(c)
    if mode!='max':raise ValueError('This report expects the frozen max-pooling rule')
    obs=read_metar();context=signals();out={}
    for split in ('selection','blind'):
        data=ROOT/'05-sequence/archive/cache' if split=='blind' else DATA
        origin=datetime.fromisoformat('2024-11-10' if split=='blind' else '2025-12-22')
        nd=56 if split=='blind' else 28
        keys=json.load((CACHE/split/'index.json').open())
        cells=np.zeros((nd,3,3),int); flips=[]
        with ProcessPoolExecutor(4) as pool:
            for k,sc in pool.map(project,[(k,data) for k in keys],chunksize=5):
                t=datetime.strptime(k,'%Y%m%d%H%M'); valid=(t.replace(tzinfo=LOCAL)+timedelta(minutes=20)).astimezone(UTC)
                if valid not in obs or 'metar_wet' not in context[k]:continue
                target=bool(obs[valid]['metar_wet']);last=int(context[k]['metar_wet'])
                pred=[sc[1]>=float(np.interp(4,[1,2,3,6,12],PARAM[:,2])),(1-alpha)*max(sc)+alpha*last>=cut,max(sc)>=cut]
                for i,p in enumerate(pred): cells[(t-origin).days,i]+=[p and target,p and not target,not p and target]
                if pred[0]!=pred[1] or pred[1]!=pred[2]:flips.append(dict(origin=k,weather_at_target=target,prior_weather=last,radar_at_15_20_25=sc,alert=pred))
        rng=np.random.default_rng(42);changes=[]
        for _ in range(2000):
            starts=rng.integers(0,nd//2,nd//2)*2;rows=np.c_[starts,starts+1].ravel();counts=cells[rows].sum(axis=0);den=counts.sum(axis=1)
            if np.all(den>0):changes.append(counts[:,0]/den)
        changes=np.array(changes)
        out[split]=dict(draws=len(changes),interval=np.quantile(changes[:,1]-changes[:,0],[.025,.975]).tolist(),
                        prior_only_interval=np.quantile(changes[:,1]-changes[:,2],[.025,.975]).tolist(),daily=cells.tolist(),flips=flips)
    (HERE/'ground-forecast-errors.json').write_text(json.dumps(out,default=lambda x:bool(x)))
    print({k:(r['draws'],r['interval'],r['prior_only_interval']) for k,r in out.items()})
if __name__=='__main__':main()
