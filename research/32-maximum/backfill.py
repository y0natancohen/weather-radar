"""Acquire radar for every gauge-wet training minute, deterministic dry controls, and full holdout calendars."""
from collections import Counter
import csv
from datetime import datetime, UTC
from functools import lru_cache
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT/'research'))
import round2_collect as radar
from frame_cache import complete

TZ = ZoneInfo('Asia/Jerusalem')
HORIZONS = (5, 10, 15, 30, 60)


@lru_cache(maxsize=131072)
def local_key(epoch):
    t = datetime.fromtimestamp(epoch*60, TZ)
    if t.replace(fold=0).utcoffset() != t.replace(fold=1).utcoffset():
        return None
    return t.strftime('%Y%m%d%H%M')


def requested():
    origins = set()
    with gzip.open(HERE/'gauge.csv.gz', 'rt') as f:
        for r in csv.DictReader(f):
            if r['target'][:10] < '2023-12-01':
                continue
            t = datetime.fromisoformat(r['target'])
            epoch = int(t.timestamp()//60)
            slot = epoch//5*5
            if float(r['mm']) > 0:
                origins.update(slot-10-h for h in HORIZONS)
            elif epoch == slot and hashlib.blake2b(str(slot).encode(),digest_size=4).digest()[0] < 4:
                origins.add(slot-25)
    for a,b in [('2026-02-01','2026-03-01'),('2026-11-23','2026-12-07')]:
        lo,hi = [int(datetime.fromisoformat(d).replace(tzinfo=TZ).timestamp()//60) for d in (a,b)]
        origins.update(range(lo,hi,5))
    stamps={local_key(o-i) for o in origins for i in (15,10,5,0)}
    stamps.discard(None)
    return stamps


def run():
    needed=requested()
    have=set()
    for folder,dirs,files in os.walk(ROOT):
        dirs[:]=[d for d in dirs if d not in ('.git','__pycache__')]
        for name in files:
            if name.endswith('.png') and name[:-4] in needed and name[:-4] not in have and complete(Path(folder,name)):
                have.add(name[:-4])
    # March is independently enumerated in full by external.py.
    pending=sorted(k for k in needed-have if not k.startswith('202503'))
    dest=HERE/'backfill-cache'
    dest.mkdir(exist_ok=True)
    radar.ROOT=dest
    path=dest/'receipts.jsonl'
    status={}
    if path.exists():
        for k,v in map(json.loads,path.read_text().splitlines()):
            status[k]=v['status']
        if any(v in ('403','429') for v in status.values()):
            raise RuntimeError('IMS previously declined this collection')
    for k in pending:
        if status.get(k) == 'ok':
            del status[k]
    old_terminal = {}
    for log in (ROOT/'research').rglob('transfers.jsonl'):
        for line in log.read_text().splitlines():
            record = json.loads(line)
            if isinstance(record,list) and len(record)==2:
                k, v = record
            elif isinstance(record,dict) and 'frame' in record and 'result' in record:
                k, v = record['frame'], record['result']
            else:
                continue
            if isinstance(v,dict) and v.get('status') in ('404','unsupported'):
                old_terminal[k] = v['status']
    reused = {k:v for k,v in old_terminal.items() if k in needed and k not in have and k not in status}
    status.update(reused)
    with path.open('a',buffering=1) as f:
        for attempt in range(2):
            keys=[k for k in pending if status.get(k) not in ('404','unsupported','ok')]
            print('pass',attempt,'requested',len(needed),'available',len(have),'remaining',len(keys),flush=True)
            for i in range(0,len(keys),128):
                for k,v in radar.transfer(keys[i:i+128]):
                    status[k]=v['status']; f.write(json.dumps([k,v])+'\n')
    report=dict(requested=len(needed),existing=len(have),requested_range=[min(needed),max(needed)],
                terminal_state=dict(Counter(status.values())), reused_earlier_receipts=dict(Counter(reused.values())),deferred_to_march=sum(k.startswith('202503') for k in needed-have))
    (HERE/'backfill.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    run()
