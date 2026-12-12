"""Replay the frozen gauge-only backup on an additional eight-week winter."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timedelta
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np
from gauge_backup import HERE,R,g,LEADS,scores

sys.path.insert(0,str(R/"07-point"))
import download_minute
START=datetime(2024,1,1,tzinfo=g.ZONE)
END=START+timedelta(weeks=8)


def run():
    folder=HERE/"work/2024/cache/gauge";folder.mkdir(parents=True,exist_ok=True)
    download_minute.HERE=folder.parent.parent
    bounds=[(START+timedelta(weeks=i),START+timedelta(weeks=i+1)) for i in range(8)]
    with ThreadPoolExecutor(2) as pool:list(pool.map(download_minute.fetch,bounds))
    obs=g.load_minutes(cache=folder)
    lock=json.loads((HERE/"gauge-lock.json").read_text())
    panels={h:[] for h in LEADS};time=START+80*g.MINUTE
    while time<END:
        history=[obs.get(time-(20+i)*g.MINUTE) for i in range(60)]
        known=None not in history
        tips=np.flatnonzero(np.array(history,float)>0) if known else []
        for h in LEADS:
            target=time+h*g.MINUTE
            if target<END and target in obs:
                panels[h].append((target.date().toordinal(),0,known,int(tips[0]) if len(tips) else 60,len(tips),int(obs[target]>0)))
        time+=5*g.MINUTE
    result=dict(start=START.isoformat(),end_exclusive=END.isoformat(),gauge_minutes=sum(START<=t<END for t in obs),files={f.name:sha256(f.read_bytes()).hexdigest() for f in sorted(folder.glob("*.gz"))},scores={})
    for h,rows in panels.items():
        if not rows:raise ValueError("No eligible station targets")
        result["scores"][h]=scores([np.array(rows)],lock[str(h)],h,"all")
    (HERE/"winter-station.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")

if __name__=="__main__":run()
