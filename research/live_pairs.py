"""Pair each target with its first issued forecast and its later observed home echo."""
import json
import statistics
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

LOCAL = ZoneInfo("Asia/Jerusalem")


def local(value):
    # The live logger includes the local timezone abbreviation after the numeric time.
    return datetime.fromisoformat(value.rsplit(" ", 1)[0]).replace(tzinfo=LOCAL)


def audit(lines):
    ages = []
    obs = {}
    forecasts = {}
    for line in lines:
        parts = line.split(" | ")
        if len(parts) < 4 or parts[2] not in ("home=rain detected", "home=no echo detected"):
            continue
        issued = local(parts[0])
        scan = local(parts[1].removeprefix("IMS scan "))
        ages.append((issued - scan).total_seconds() / 60)
        obs[scan] = (issued, parts[2] == "home=rain detected")
        if len(parts) < 8 or not parts[4].startswith("forecast for "):
            continue
        target = local(parts[4].removeprefix("forecast for "))
        if target > issued:
            forecasts.setdefault(target, (issued, parts[5] == "primary=echo", parts[6] == "previous=echo"))
    counts = {name: dict(hits=0, misses=0, false_alarms=0, correct_dry=0) for name in ("primary", "previous")}
    for target, (issued, primary, previous) in forecasts.items():
        if target in obs and obs[target][0] > issued:
            wet = obs[target][1]
            for name, pred in (("primary", primary), ("previous", previous)):
                outcome = ("hits" if pred else "misses") if wet else ("false_alarms" if pred else "correct_dry")
                counts[name][outcome] += 1
    return dict(unique_target_times=len(forecasts), matched=sum(counts["primary"].values()),
                median_scan_age_minutes=statistics.median(ages) if ages else None, counts=counts)


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1]).read_text().splitlines()), indent=2))
