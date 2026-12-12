"""Fetch day-ahead archived GFS forecasts onshore and 35 km offshore."""
import csv
from datetime import datetime,timedelta,timezone
import json
from pathlib import Path
import subprocess
from urllib.parse import urlencode
from zoneinfo import ZoneInfo

OUT=Path(__file__).resolve().parent
SPLITS=(("2024-11-09","2025-01-05"),("2025-10-26","2026-01-19"),("2026-03-15","2026-04-13"),("2026-10-11","2026-11-23"))
VARS="precipitation relative_humidity_2m pressure_msl wind_speed_10m wind_direction_10m cape cloud_cover_low".split()
def main():
    rows={}
    for start,end in SPLITS:
        for point,lon in (("land",34.78),("sea",34.40)):
            query=dict(latitude=32.08,longitude=lon,start_date=start,end_date=end,models="gfs_seamless",
                       hourly=",".join(k+"_previous_day1" for k in VARS),cell_selection="nearest")
            url="https://previous-runs-api.open-meteo.com/v1/forecast?"+urlencode(query)
            p=OUT/(start+"-"+point+".json")
            if not p.exists():
                raw=subprocess.check_output(["curl","-fsSL","--max-time","45","--retry","2",url])
                data=json.loads(raw)
                if "hourly" not in data: raise ValueError(data)
                p.write_bytes(raw)
            data=json.loads(p.read_text())["hourly"]
            for i,t in enumerate(data["time"]):
                local=datetime.fromisoformat(t).replace(tzinfo=timezone.utc).astimezone(ZoneInfo("Asia/Jerusalem"))
                key=local.strftime("%Y%m%d%H%M")
                vals={point+"_"+v:data[v+"_previous_day1"][i] for v in VARS}
                rows.setdefault(key,{}).update(vals)
    (OUT/"features.json").write_text(json.dumps(rows,allow_nan=False))
    print(len(rows),"local hourly origins; populated first key",next(iter(rows.items())))
if __name__=="__main__": main()
