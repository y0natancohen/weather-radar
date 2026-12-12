"""Download archived routine and special airport reports from the Iowa Environmental Mesonet."""
from datetime import date
from pathlib import Path
import subprocess
from urllib.parse import urlencode
BASE='https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py'
OUT=Path(__file__).resolve().parent/'raw'
if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    for name,start,end in [('llbg','2024-11-07','2026-01-20'),('llbg_future','2026-03-13','2026-04-13'),('llbg_second','2026-10-08','2026-11-23')]:
        a,b=date.fromisoformat(start),date.fromisoformat(end)
        q=dict(station='LLBG',data='all',year1=a.year,month1=a.month,day1=a.day,year2=b.year,month2=b.month,day2=b.day,
               tz='Etc/UTC',format='onlycomma',latlon='no',elev='no',missing='M',trace='T',direct='no',report_type=[3,4])
        response=subprocess.check_output(['curl','-fsSL','--max-time','90',BASE+'?'+urlencode(q,doseq=True)])
        if not response.startswith(b'station,valid,'):raise ValueError('Unexpected IEM response')
        target=OUT/(name+'.csv'); tmp=target.with_suffix('.part');tmp.write_bytes(response);tmp.replace(target)
