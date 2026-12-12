"""Compare recorded weather at LLBG with differing radar support around the airport."""
from datetime import datetime,timedelta
import json
import numpy as np
from air_study import HERE,CACHE,pixel,CENTER,HALF_SCORE
from signals import read_metar,LOCAL,UTC

def measure(stage,obs):
    px,py=pixel(32.011,34.887); x,y=px-CENTER[0]+HALF_SCORE,py-CENTER[1]+HALF_SCORE
    totals={};examples={}
    for k in json.loads((CACHE/stage/'index.json').read_text()):
        t=datetime.strptime(k,'%Y%m%d%H%M').replace(tzinfo=LOCAL)-timedelta(minutes=10)
        if t.astimezone(UTC) not in obs:continue
        wet=bool(obs[t.astimezone(UTC)]['metar_wet'])
        with np.load(CACHE/stage/(k+'.npz')) as z:past=z['past']
        for radius in [0,1,2]:
            patch=past[:,y-radius:y+radius+1,x-radius:x+radius+1]
            for method,hist in [('exact',patch[1:2]),('recent_two',patch[:2]),('center_three',patch[:3])]:
                active=hist.reshape(len(hist),-1).any(axis=1)
                for req in ([1,2] if method=='center_three' else [1]):
                    name=f'r{radius}_{method}_{req}'
                    pred=int(active.sum())>=req
                    row=totals.setdefault(name,dict(hit=0,miss=0,fp=0,tn=0))
                    counter='hit' if wet and pred else 'miss' if wet else 'fp' if pred else 'tn'
                    row[counter]+=1
                    if name=='r0_exact_1' and counter in ('miss','fp'):
                        examples[k]={'label':counter,'airport_time':t.isoformat(),'pixel_timeline':past[:,y,x].astype(int).tolist(),'nearby_wet_pixels':past[:,y-2:y+3,x-2:x+3].sum(axis=(1,2)).astype(int).tolist()}
    for r in totals.values():
        r['csi']=r['hit']/(r['hit']+r['miss']+r['fp'])
    return dict(rules=totals,examples=examples)
def main():
    obs=read_metar();out={}
    dev=measure('dev',obs)
    name=max(dev['rules'],key=lambda n:dev['rules'][n]['csi'])
    with (HERE/'airport-match-lock.json').open('x') as f:json.dump(dict(rule=name),f)
    out['dev']=dev
    for stage in ('selection','blind'):out[stage]=measure(stage,obs)
    (HERE/'airport-match.json').write_text(json.dumps(out))
    print('frozen',name)
    for label,a in out.items():print(label,{n:a['rules'][n] for n in ('r0_exact_1',name)})
if __name__=='__main__':main()
