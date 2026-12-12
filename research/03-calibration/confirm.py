"""Evaluate the frozen probability mapping against the independent January archive."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from calibration_study import OUT, ROOT, collect, compare, dump
from round2_runner import schedule
from datetime import date


def main():
    freeze = json.loads((OUT/"freeze.json").read_text())
    assert freeze["source_sha256"] == hashlib.sha256((ROOT/"calibration_study.py").read_bytes()).hexdigest()
    name = freeze["finalist"]
    archive = ROOT/"03-coverage"
    raw = (archive/"manifest.json").read_bytes()
    manifest = json.loads(raw)
    times = schedule(date(2025,1,5),6)
    assert set(manifest["origins"]) == {t.strftime("%Y%m%d%H%M") for t in times}
    days, coverage = collect("2025-01-05",archive/"cache",6)
    assert sum(coverage["accepted"]) == len(manifest["usable"])
    dump("confirm.json",dict(coverage=coverage,manifest_sha256=hashlib.sha256(raw).hexdigest(),
                             results=compare(days,{"raw":None,name:np.array(freeze["curves"][name])})))


if __name__ == "__main__":
    main()
