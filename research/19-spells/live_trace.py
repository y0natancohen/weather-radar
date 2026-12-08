"""Collect the available station trace surrounding the first prospective wet target."""
from datetime import datetime
import gzip
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"16-forward"))
from shadow import BASE, LOCAL, STANDARD, forecast, retrieve


def main():
    dest=HERE/"live-trace.json"
    if dest.exists():
        return
    begin=datetime(2026,12,8,2,20,tzinfo=LOCAL)
    end=datetime.now(LOCAL).replace(second=0,microsecond=0)
    tag=f"{begin.astimezone(STANDARD):%Y%m%d%H%M}-{end.astimezone(STANDARD):%Y%m%d%H%M}"
    with TemporaryDirectory() as tmp:
        folder=Path(tmp)
        body=folder/"gauge.json"
        receipt=retrieve(f"{BASE}/en/envista_station_data_time_range/299/Rain_1_min/{tag.replace('-','/')}/1/W/C/M/W",body)
        if not receipt["ok"]:
            raise RuntimeError(receipt)
        (folder/f"minute-{tag}.json.gz").write_bytes(gzip.compress(body.read_bytes(),mtime=0))
        obs=forecast.winter.load_minutes(cache=folder)
    values={k.astimezone(LOCAL).isoformat():v for k,v in sorted(obs.items()) if begin<=k<=end}
    if not values:
        raise ValueError("No known coastal station minutes")
    out=dict(receipt=receipt,known=len(values),first=min(values),last=max(values),minutes_mm=values)
    with dest.open("x") as f:
        json.dump(out,f,indent=2)

if __name__=="__main__":
    main()
