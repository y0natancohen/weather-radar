"""Verify archive reconstruction on winter 2024 with its explicit dry readings withheld."""
import json
from datetime import datetime
from reconcile import reconstruct
from gauge_backup import HERE,g

def run():
    start=datetime(2024,1,1,tzinfo=g.ZONE);end=start+56*1440*g.MINUTE
    base=HERE/"work/2024";obs=g.load_minutes(cache=base/"cache/gauge")
    wet={t:mm for t,mm in obs.items() if mm>0}
    restored,stats=reconstruct(start,56*1440,wet,base/"ten-minute")
    shared=[t for t in restored if t in obs and start<=t<end]
    differences=sum(obs[t]!=restored[t] for t in shared)
    if differences:raise ValueError("Recovered precipitation differs from observed value")
    simulated={t:mm for t,mm in wet.items() if start+10*g.MINUTE<t<end-10*g.MINUTE}
    removed=next(t for t in sorted(simulated) if t in restored)
    before=dict(wet);before.pop(removed)
    lost,missing=reconstruct(start,56*1440,before,base/"ten-minute")
    if removed in lost:raise ValueError("A missing tip was replaced with zero")
    result=dict(matched=len(shared),differences=differences,reconstructed=stats,masked_positive=removed.isoformat(),
                hidden_positive_stayed_unknown=removed not in lost,extra_mismatched_intervals=missing["mismatch"]-stats["mismatch"])
    (HERE/"reconstruction-check.json").write_text(json.dumps(result,indent=2)+"\n")
if __name__=="__main__":run()
