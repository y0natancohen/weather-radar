"""Paired tests of as-of airport/upper-air additions to frozen radar growth model."""
import argparse,csv,hashlib,json,sys
from datetime import datetime
from pathlib import Path
import numpy as np,cv2

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))
from judge import compare,metrics,judge,safe
from models import CENTRAL,counts,CENTER,HALF_SCORE,pixel
# ROOT/study.py shadows this filename when imported within the stage entry point.
from study import HOME,clean
CACHE=ROOT/'05-sequence'/'cache'
FIRST=dict(dev='2025-11-24',selection='2025-12-22',blind='2024-11-10',warning20='2024-11-10',warning25='2024-11-10')
FAMILIES=dict(airport_steer=(.04,.10,.20),upper_steer=(.04,.10,.20),reported_rain=(.025,.06,.12,-.025,-.06),
              humidity=(.03,.08,.15),pressure_fall=(.03,.08,.15),upper_humidity=(.03,.08,.15),shear_spread=(.15,.35,.65), low_conf_steer=(.08,.18,.35),
              rain_fringe=(.15,.35,-.15),dry_fade=(.16,.4,-.16),
              moist_growth=(.16,.4,-.16), upper_damp=(.12,.30,-.12),airport_anchor=(.05,.13,.3),airport_drytail=(.15,.35,.65),wind_consensus=(.04,.12,.25),cloud_layer=(.06,.15,.30),layer_depth=(.08,.20,-.08),shear_gate=(.15,.30,-.15))
YY,XX=np.indices(CENTRAL.shape,dtype=np.float32)
# Outside the verification crop the parent score is unknown. Taper displacement to zero at the edge.
edge=np.minimum.reduce([XX,YY,(XX.shape[1]-1)-XX,(YY.shape[0]-1)-YY])
def signals():
    rows={}
    for r in csv.DictReader((HERE/'signals.csv').open()):
        rows[r['origin']]={k:float(v) for k,v in r.items() if v and k not in ('origin','metar_utc','sonde_nominal_utc')}
    return rows
def add_family(p,radar,air,lead,name,gain):
    if lead<=10:return p
    avail=air.__contains__
    h=min(1,lead/15)
    if name in ('airport_steer','upper_steer','low_conf_steer','wind_consensus','cloud_layer'):
        uk,vk=('metar_u','metar_v') if name in ('airport_steer','low_conf_steer') else ('sonde_u850','sonde_v850')
        if not avail(uk) or not avail(vk):return p
        # ~620 m per radar pixel. Eastward increases x and northward decreases image y.
        u,v=air[uk],air[vk]
        if name=='cloud_layer':
            if not all('sonde_u'+lev in air and 'sonde_rh'+lev in air for lev in ('700','850','925')):return p
            # Humid layers should dominate the steering estimate if the echoes originate there.
            w=np.array([max(air['sonde_rh'+lev]-60,0) for lev in ('700','850','925')])
            if w.sum()==0:return p
            u,v=[np.average([air['sonde_'+axis+lev] for lev in ('700','850','925')],weights=w) for axis in ('u','v')]
        dx=np.clip(u*300/620-radar['vx'],-7,7)
        dy=np.clip(-v*300/620-radar['vy'],-7,7)
        factor=np.float32(lead/5*gain)
        if name=='wind_consensus':
            if not avail('metar_u') or not avail('metar_v'):return p
            # Agreement of independently measured surface and 850-hPa vectors.
            dot=u*air['metar_u']+v*air['metar_v']
            cos=dot/max(np.hypot(u,v)*np.hypot(air['metar_u'],air['metar_v']),.01)
            factor=factor*np.float32(np.clip((cos-.65)/.35,0,1))*np.clip(1-np.hypot(radar['vx'],radar['vy'])/4,0,1)
        if name=='low_conf_steer':
            factor=factor*np.clip(1-np.hypot(radar['vx'],radar['vy'])/3,0,1)
        return cv2.remap(p,(XX-np.clip(factor*dx,-edge,edge)).astype(np.float32),(YY-np.clip(factor*dy,-edge,edge)).astype(np.float32),cv2.INTER_LINEAR)
    if name=='layer_depth' and avail('sonde_rh700') and avail('sonde_rh925'):
        humid=np.clip((min(air['sonde_rh700'],air['sonde_rh925'])-60)/30,-1,1)
        return np.clip(p+gain*humid*np.maximum(radar['blur6']-radar['blur2'],0),0,1)
    if name=='shear_gate' and avail('sonde_shear') and avail('metar_wet'):
        shear=np.clip(air['sonde_shear']/15,0,1)
        return np.clip(p+gain*shear*air['metar_wet']*np.maximum(radar['blur6']-radar['blur2'],0),0,1)
    if name=='airport_anchor' and avail('metar_wet'):
        ax,ay=pixel(32.011,34.887); cx,cy=CENTER
        elapsed=(lead+air['metar_age_min'])/5
        dist2=(XX-(ax-cx+HALF_SCORE)-elapsed*radar['vx'])**2 + (YY-(ay-cy+HALF_SCORE)-elapsed*radar['vy'])**2
        gate=np.exp(-dist2/(2*8**2))
        return np.clip(p+gain*gate*(air['metar_wet']-p)*4*p*(1-p),0,1)
    if name=='airport_drytail' and avail('metar_wet'):
        support=air['metar_wet']*np.clip((radar['blur2']-radar['blur6'])*4,0,1)
        return np.clip(p+gain*support*np.minimum(radar['correction'],0),0,1)
    if name=='rain_fringe' and avail('metar_wet'):
        gate=max(air['metar_wet'],air.get('metar_low_ceiling',0)*.5)
        return np.clip(p+gain*gate*np.maximum(radar['blur6']-radar['blur2'],0),0,1)
    if name=='dry_fade' and avail('metar_rh'):
        return np.clip(p+gain*np.clip((80-air['metar_rh'])/30,0,1)*np.minimum(radar['correction'],0),0,1)
    if name=='moist_growth' and avail('sonde_rh850'):
        return np.clip(p+gain*np.clip((air['sonde_rh850']-70)/30,-1,1)*np.maximum(radar['correction'],0),0,1)
    if name=='upper_damp' and avail('sonde_shear'):
        return np.clip(p-gain*np.clip(air['sonde_shear']/15,0,1)*radar['correction'],0,1)
    if name=='reported_rain' and avail('metar_wet'):z=air['metar_wet']
    elif name=='humidity' and avail('metar_rh'):z=np.clip((air['metar_rh']-75)/25,-1,1)
    elif name=='pressure_fall' and avail('metar_pressure_change3h'):z=np.clip(-air['metar_pressure_change3h']/2,-1,1)
    elif name=='upper_humidity' and avail('sonde_rh850'):z=np.clip((air['sonde_rh850']-70)/30,-1,1)
    elif name=='shear_spread' and avail('sonde_shear'):
        return np.clip(p+gain*np.clip(air['sonde_shear']/15,0,1)*(radar['blur6']-radar['blur2']),0,1)
    else:return p
    return np.clip(p+4*gain*h*z*p*(1-p),0,1)
def predict(p,radar,air,lead,terms):
    for name,gain in terms:p=add_family(p,radar,air,lead,name,gain)
    return p
def source_summary(air):
    return [str(int(air.get('metar_wet',-1))),str(round(air['sonde_shear']/5)*5) if 'sonde_shear'in air else 'missing']
def run(split,arms,error_cases=False,overrides=None):
    folder=CACHE/split
    ts=json.loads((folder/'index.json').read_text())
    rows=signals() if overrides is None else overrides
    totals=None;starts=datetime.fromisoformat(FIRST[split])
    cases=[];n_m=0;n_s=0;gaps=[]
    for stamp in ts:
        t=datetime.strptime(stamp,'%Y%m%d%H%M')
        air=rows[stamp];n_m+=int('metar_age_min'in air);n_s+=int('sonde_age_min'in air)
        day=(t-starts).days
        with np.load(folder/(stamp+'.npz')) as z:
            fields={k:z[k] for k in ('vx','vy','blur6','blur2','combined','correction')}
            minutes,cutoff,truth=z['minutes'],z['cutoff'],z['truth'].astype(bool)
            past=z['past'] if error_cases else None
        if totals is None:totals=np.zeros((len(arms),28 if split in ('dev','selection') else 56,len(minutes),3,5))
        d=totals[:,day]
        for j,m in enumerate(minutes):
            rad={k:v[j] for k,v in fields.items()};p=rad['combined'];b=p>=cutoff[j]
            for i,terms in enumerate(arms.values()):
                q=predict(p,rad,air,m,terms);f=q>=cutoff[j]
                d[i,j]+=counts(f,q,truth[j],HOME)
                if error_cases and i>0 and (m==15 or len(minutes)==1):
                    y=truth[j];cen=CENTRAL
                    newly_fp=(~b & f & ~y & cen);newly_fn=(b & ~f & y & cen)
                    recovered_fp=(b & ~f & ~y & cen);recovered_fn=(~b & f & y & cen)
                    flips=newly_fp | newly_fn | recovered_fp | recovered_fn
                    if flips.any():
                        exemplar=[]
                        for typ,mask in [('new_false_alarm',newly_fp),('new_miss',newly_fn),('fixed_false_alarm',recovered_fp),('fixed_miss',recovered_fn)]:
                            loc=np.argwhere(mask)
                            if len(loc):
                                cy,cx=map(int,loc[len(loc)//2]);exemplar.append(dict(type=typ,y=cy,x=cx,base=float(p[cy,cx]),candidate=float(q[cy,cx]),truth=int(y[cy,cx]),past=past[:,cy,cx].astype(int).tolist(),future=truth[:,cy,cx].astype(int).tolist()))
                        cases.append(dict(origin=stamp,arm=list(arms)[i],lead=int(m),new_fp=int(newly_fp.sum()),new_fn=int(newly_fn.sum()),fixed_fp=int(recovered_fp.sum()),fixed_fn=int(recovered_fn.sum()),examples=exemplar,context=air))
    result=dict(split=split,accepted=len(ts),metar_available=n_m,sonde_available=n_s,minutes=minutes.tolist(),arms={})
    for (name,terms),a in zip(arms.items(),totals):
        row=dict(terms=terms,metrics=metrics(a),days=a.tolist())
        if len(minutes)==5:
            row.update(delta=compare(a,totals[0]),half15=[compare(x,y)['gain15'] for x,y in zip(np.array_split(a,2),np.array_split(totals[0],2))])
        result['arms'][name]=row
    if error_cases:
        (HERE/f'{split}-errors.json').write_text(json.dumps(clean(cases),allow_nan=False))
    return clean(result)
def write(name,data):
    payload=json.dumps(clean(data),allow_nan=False)
    with (HERE/(name+'.json')).open('x') as f:f.write(payload)
def register():
    arms={'parent':[]}
    for family,amps in FAMILIES.items():
        for a in amps:arms[f'{family}:{a}']=[(family,a)]
    dev=run('dev',arms)
    write('development',dev)
    best={}
    for group,fs in [('airport',['airport_steer','reported_rain','pressure_fall','humidity','low_conf_steer','rain_fringe','dry_fade','airport_anchor','airport_drytail']),('balloon',['upper_steer','upper_humidity','shear_spread','moist_growth','upper_damp','cloud_layer','layer_depth']),('cross_source',['wind_consensus','shear_gate'])]:
        candidates={n:r for n,r in dev['arms'].items() if n!='parent' and n.split(':')[0] in fs}
        champ=max(candidates,key=lambda n:(safe(candidates[n]['delta']),candidates[n]['delta']['gain15']))
        best[group]=candidates[champ]['terms']
    finalists={'parent':[],**best,'joint':best['airport']+best['balloon']}
    write('development-picks',finalists)
    val=run('selection',finalists)
    write('selection',val)
    # Choose the feasible selection champion and allow HOLD if it fails impact.
    c=max((n for n in finalists if n!='parent'),key=lambda n:(safe(val['arms'][n]['delta']),val['arms'][n]['delta']['gain15']))
    lock=dict(name=c,terms=finalists[c],selection=val['arms'][c]['delta'],signal_hash=hashlib.sha256((HERE/'signals.csv').read_bytes()).hexdigest())
    write('locked',lock)
    print(lock)
def confirm():
    lock=json.loads((HERE/'locked.json').read_text())
    if lock['signal_hash']!=hashlib.sha256((HERE/'signals.csv').read_bytes()).hexdigest():raise ValueError('signals changed')
    picks=json.loads((HERE/'development-picks.json').read_text())
    for stage in ('blind','warning20','warning25'):
        outfile=HERE/(stage+'.json')
        if outfile.exists():
            res=json.loads(outfile.read_text())
        else:
            res=run(stage,{**picks,'winner':lock['terms']},True)
            write(stage,res)
        if stage=='blind':
            ds=[res['arms'][n]['days'] for n in ('winner','parent')]
            j=judge(lock['selection'],ds,bool(res['accepted']/223>=.8 and np.count_nonzero(np.array(ds[0])[:,2,0,2])>=4))
            write('verdict',j);print(j)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['register','confirm']);s=p.parse_args()
    if s.phase=='register':register()
    else:confirm()
