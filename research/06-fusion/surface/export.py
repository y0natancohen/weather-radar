from datetime import datetime,timedelta
import json, math
from study_surface import HERE,BANK,inputs,DATE
stamps=set()
for split in ("dev","selection","blind","warning20","warning25"):
    stamps.update(json.loads((BANK/split/"index.json").read_text()))
for first in ("2025-10-27","2026-03-16"):
    base=datetime.fromisoformat(first)
    for step in range(112):stamps.add((base+timedelta(hours=6*step)).strftime(DATE))
data={s:{k:(None if isinstance(v,float) and not math.isfinite(v) else v) for k,v in inputs(s).items()} for s in sorted(stamps)}
(HERE/"surface-features.json").write_text(json.dumps(data,separators=(",",":"),allow_nan=False))
print(len(stamps),"station feature rows")
