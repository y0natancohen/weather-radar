"""Estimate wet-date support of fixed-length windows using historical development winters."""
from datetime import date, datetime, timedelta
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"07-point"))
from judge_point import ZONE
from observations import load_minutes


def main():
    obs = load_minutes(extra_dir=HERE.parent/"13-winter/cache/gauge")
    result = {}
    for left,right in [(date(2024,11,10),date(2025,3,2)),(date(2025,11,24),date(2025,12,22))]:
        start=datetime.combine(left,datetime.min.time(),tzinfo=ZONE)
        n=(right-left).days
        wet, known = [], []
        for d in range(n):
            values = [obs.get(start+timedelta(days=d,minutes=m)) for m in range(0,1440,5)]
            wet.append(sum(v is not None and v>0 for v in values))
            known.append(sum(v is not None for v in values))
        info = {}
        for length in (14,28,42,56):
            if length>n: continue
            windows = [(sum(known[i:i+length])/(288*length),sum(v>0 for v in wet[i:i+length]),
                        sum(wet[i:i+length])) for i in range(n-length+1)]
            info[length] = dict(windows=len(windows),min_coverage=min(r[0] for r in windows),
                                meeting_five_wet_dates=sum(r[1]>=5 for r in windows),
                                min_median_max_wet_dates=np.quantile([r[1] for r in windows],[0,.5,1]).tolist(),
                                min_median_max_wet_targets=np.quantile([r[2] for r in windows],[0,.5,1]).tolist())
        result[left.isoformat()] = info
    (HERE/"window-design.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main()
