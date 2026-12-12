from pathlib import Path
from datetime import datetime, timedelta
import json,sys
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
import round2_collect as archive
from prepare import stamps

def main():
    archive.ROOT=here/"cache"
    archive.ROOT.mkdir(exist_ok=True)
    core={}; supplemental={}
    for day in ("2025-10-27","2026-03-16"):
        start=datetime.fromisoformat(day)
        for i in range(1,112):
            t=start+timedelta(hours=6*i)
            core[archive.key(t)]=[archive.key(s) for s in stamps(t)]
            supplemental[archive.key(t)]=[archive.key(t+timedelta(minutes=n)) for n in (20,25)]
    for name,origins in (("manifest",core),("supplement",supplemental)):
        dest=here/(name+".json")
        if dest.exists(): continue
        keys=sorted({k for r in origins.values() for k in r})
        log=here/"cache"/(name+".jsonl")
        rows=dict(json.loads(s) for s in log.read_text().splitlines()) if log.exists() else {}
        with log.open("a",buffering=1) as f:
            for _ in range(3):
                pending=[k for k in keys if k not in rows or rows[k]["status"] not in ("ok","404","unsupported")]
                for i in range(0,len(pending),100):
                    for k,v in archive.transfer(pending[i:i+100]):
                        rows[k]=v
                        print(json.dumps([k,v]),file=f)
        usable=[s for s,ks in origins.items() if all(rows[k]["status"]=="ok" for k in ks)]
        archive.write_json(dest,dict(origins=origins,usable=usable,frames=rows,source=archive.BASE))
        print(name,len(usable),len(origins),flush=True)
if __name__=="__main__": main()
