"""Train a simple alert at the airport on actual reported present weather."""
from concurrent.futures import ProcessPoolExecutor
import json
from datetime import datetime,timedelta
import numpy as np, cv2
from air_study import HERE,ROOT,CACHE,CENTER,HALF_SCORE,pixel,signals
from signals import read_metar,LOCAL,UTC
from warning_time_eval import forecasts
from models import image_fields
from prepare import DATA
PARAM=np.array([s.split(':') for s in json.loads((ROOT/'04-combination/freeze.json').read_text())['finalist'].split('|')],float)
X,Y=pixel(32.011,34.887)
X=X-CENTER[0]+HALF_SCORE
Y=Y-CENTER[1]+HALF_SCORE
def project(job):
    s,folder=job
    cv2.setNumThreads(1)
    issue=datetime.strptime(s,'%Y%m%d%H%M')
    past=[image_fields(folder/((issue+timedelta(minutes=i)).strftime('%Y%m%d%H%M')+'.png')) for i in (-15,-10,-5,0)]
    return s,[float(pair[1][0][Y,X]) for _,pair in forecasts(past,[3,4,5],PARAM)]
def score(f,y):
    hit=(f&y).sum();miss=(~f&y).sum();fp=(f&~y).sum()
    return dict(hit=int(hit),miss=int(miss),fp=int(fp),CSI=float(hit/(hit+miss+fp)))
def run():
    obs=read_metar();context=signals();res={}
    archive=ROOT/'05-sequence/archive/cache'
    for split in ('dev','selection','blind'):
        keys=json.loads((CACHE/split/'index.json').read_text())
        with ProcessPoolExecutor(4) as pool:
            preds=dict(pool.map(project,[(k,archive if split=='blind' else DATA) for k in keys],chunksize=5))
        matrix=[];wet=[];last=[]
        for k,sc in preds.items():
            valid=(datetime.strptime(k,'%Y%m%d%H%M').replace(tzinfo=LOCAL)+timedelta(minutes=20)).astimezone(UTC)
            if valid in obs and 'metar_wet' in context[k]:
                matrix.append(sc);wet.append(bool(obs[valid]['metar_wet']));last.append(context[k]['metar_wet'])
        a=np.array(matrix);y=np.array(wet,bool);p=np.array(last)
        results={'exact_frozen':score(a[:,1]>=float(np.interp(4,[1,2,3,6,12],PARAM[:,2])),y),'previous_report':score(p.astype(bool),y)}
        for name,feature in [('exact',a[:,1]),('max',a.max(axis=1)),('mean',a.mean(axis=1))]:
            for alpha in (0,.08,.18):
                for cut in (.2,.25,.3,.35,.4,.45,.5):
                    prob=(1-alpha)*feature+alpha*p
                    results[f'{name}-{alpha}-{cut}']=score(prob>=cut,y)
        res[split]=dict(n=len(y),wet=int(y.sum()),arms=results)
        if split=='dev':
            top=max(results,key=lambda k:results[k]['CSI'])
            with (HERE/'ground-forecast-lock.json').open('x') as f:json.dump(dict(winner=top),f)
    (HERE/'ground-forecast.json').write_text(json.dumps(res))
    print(top,[(split,a['n'],a['wet'],a['arms']['exact_frozen'],a['arms'][top]) for split,a in res.items()])
if __name__=='__main__':run()
