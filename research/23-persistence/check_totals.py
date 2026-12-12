"""Reconcile the new minute archive against separately published ten-minute totals."""
import json
import sys
from gauge_backup import HERE,R,g

sys.path.insert(0,str(R/"08-point"))
import new_epoch

def run():
    new_epoch.CACHE=HERE/"work/2024/ten-minute"
    new_epoch.CACHE.mkdir(exist_ok=True)
    new_epoch.DATES={"winter_2024":("2024-01-01","2024-02-26")}
    obs=g.load_minutes(cache=HERE/"work/2024/cache/gauge")
    result=new_epoch.audit_gauge(obs)
    (HERE/"gauge-totals.json").write_text(json.dumps(result,indent=2)+"\n")
if __name__=="__main__":run()
