"""Show one live +15-minute champion and challenger forecast for Tel Aviv."""
import argparse
from contextlib import redirect_stdout
from datetime import UTC, datetime, timedelta
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zoneinfo import ZoneInfo

import live_gauge

LOCAL = ZoneInfo("Asia/Jerusalem")
LABELS = ("dry", "very light", "light", "moderate", "heavy")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--location", type=Path, help="JSON file with latitude and longitude. Default: Tel Aviv Coast station.")
    args = parser.parse_args()
    with redirect_stdout(sys.stderr):
        import live_inputs
    now = datetime.now(UTC)
    slot = now.replace(minute=now.minute - now.minute % 5, second=0, microsecond=0)
    issue = int(slot.timestamp() // 60)
    readings, _ = live_gauge.fetch(issue - 79, issue - 20)
    with TemporaryDirectory() as directory:
        location = args.location
        if location is None:
            location = Path(directory) / "station.json"
            lat, lon = live_inputs.COAST
            location.write_text(json.dumps({"latitude": lat, "longitude": lon}))
        forecast = live_inputs.predict(slot, live_gauge.features(readings, issue), location_file=location)
    site = forecast["sites"]["home"]
    issued = datetime.now(UTC)
    target = slot + timedelta(minutes=15)
    if issued >= target:
        raise TimeoutError("The forecast target passed while retrieving IMS observations.")
    result = {"location": "configured point" if args.location else "Tel Aviv Coast",
              "generated": issued.astimezone(LOCAL).isoformat(timespec="seconds"),
              "issue_slot": slot.astimezone(LOCAL).isoformat(),
              "target": target.astimezone(LOCAL).isoformat(),
              "growth": site["features"][0], "active": site["active"]}
    for name in ("champion", "challenger"):
        result[name + "_percent"] = dict(zip(LABELS, (round(p * 100, 3) for p in site[name]), strict=True))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
