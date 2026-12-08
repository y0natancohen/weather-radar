"""Compare coastal gauge minute sums with the IMS ten-minute archive over the winter panel."""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "08-point"))
import new_epoch


if __name__ == "__main__":
    new_epoch.CACHE = HERE / "cache" / "ten-minute"
    new_epoch.CACHE.mkdir(exist_ok=True)
    new_epoch.DATES = {"winter": ("2025-01-05", "2025-03-02")}
    minutes = new_epoch.load_minutes(cache=HERE / "cache/gauge")
    result = new_epoch.audit_gauge(minutes)
    (HERE / "gauge-audit.json").write_text(json.dumps(result, indent=2)+"\n")
    print(result)
