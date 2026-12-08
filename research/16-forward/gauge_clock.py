"""Count wet dates attainable on each minute phase, before imposing radar support."""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from acquire import PERIODS, GAUGE, ZONE, archive


def main():
    obs = archive.load_minutes(cache=GAUGE)
    output = {}
    for key,(start,end) in PERIODS.items():
        points = [(t.astimezone(ZONE),v) for t,v in obs.items() if start<=t<end]
        period = {}
        for phase in ("all",0,1,2,3,4):
            subset = [(t,v) for t,v in points if phase=="all" or t.minute%5==phase]
            wet = [(t,v) for t,v in subset if v>0]
            period[str(phase)] = dict(known=len(subset),wet=len(wet),
                                      wet_dates=sorted({t.date().isoformat() for t,v in wet}),
                                      mm=sum(v for t,v in wet))
        output[key] = period
    (HERE/"gauge-clock.json").write_text(json.dumps(output,indent=2)+"\n")


if __name__=="__main__":
    main()
