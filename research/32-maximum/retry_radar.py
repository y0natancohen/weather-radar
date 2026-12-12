"""Resolve transport failures separately from confirmed archive gaps, with longer timeouts."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import round2_collect as radar


def fetch(k):
    part=radar.ROOT/(k+'.part')
    r=subprocess.run(['curl','-sL','--retry','1','--max-time','24','-w','%{http_code}',
                      '-o',str(part),radar.BASE+k+'_0.png'],capture_output=True,text=True)
    if r.stdout in ('429','403'):
        raise RuntimeError('IMS declined requests')
    if not r.returncode and r.stdout=='200':
        return k,radar.validate(k,part)
    part.unlink(missing_ok=True)
    return k,dict(status=r.stdout or '000',curl_exit=r.returncode)


def main():
    radar.ROOT=HERE/'backfill-cache'
    path=radar.ROOT/'receipts.jsonl'
    status={k:v['status'] for k,v in map(json.loads,path.read_text().splitlines())}
    pending=sorted((k for k,v in status.items() if v not in ('ok','404','unsupported')),reverse=True)
    with path.open('a',buffering=1) as f, ThreadPoolExecutor(max_workers=4) as workers:
        for i in range(0,len(pending),4):
            for k,v in workers.map(fetch,pending[i:i+4]):
                status[k]=v['status'];f.write(json.dumps([k,v])+'\n')
    report=HERE/'backfill.json'
    meta=json.loads(report.read_bytes())
    meta['download_receipts_final']=dict(Counter(status.values()))
    meta['remaining_transport_failures']=[k for k,v in status.items() if v not in ('ok','404','unsupported')]
    report.write_text(json.dumps(meta,indent=2)+'\n')
    print(meta['download_receipts_final'],flush=True)

if __name__=='__main__':
    main()
