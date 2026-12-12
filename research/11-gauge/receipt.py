"""Capture the observed freshness of the IMS one-minute gauge response."""
from datetime import UTC, datetime, timedelta, timezone
import json
import math
from pathlib import Path
import subprocess
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
MINUTE = timedelta(minutes=1)
WINTER = timezone(timedelta(hours=2))
LOCAL = ZoneInfo("Asia/Jerusalem")


def probe():
    request = datetime.now(UTC)
    end = request.astimezone(WINTER).replace(second=0, microsecond=0)
    start = end - 240 * MINUTE
    url = ("https://ims.gov.il/en/envista_station_data_time_range/299/Rain_1_min/"
           f"{start:%Y%m%d%H%M}/{end:%Y%m%d%H%M}/1/W/C/M/W")
    raw = subprocess.check_output(["curl", "-fsSL", "--max-time", "30", "--retry", "1", url])
    receipt = datetime.now(UTC)
    records = json.loads(raw)["data"]["records"]
    values = {}
    for row in records:
        stamp = datetime.fromisoformat(row["orig_winter_date"]).replace(tzinfo=WINTER)
        if row["sid"] != "299" or not start <= stamp <= end:
            raise ValueError("Unexpected station or time range")
        value = row["Rain_1_min"]
        if value is None:
            continue
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"Invalid gauge observation at {stamp}")
        if stamp in values and value != values[stamp]:
            raise ValueError(f"Inconsistent readings at {stamp}")
        values[stamp] = value
    latest = max(values)
    return dict(url=url, requested_at=request.astimezone(LOCAL).isoformat(),
                received_at=receipt.astimezone(LOCAL).isoformat(),
                latest=latest.astimezone(LOCAL).isoformat(),
                age_minutes=(receipt - latest) / MINUTE, records=len(records),
                valid_minutes=len(values),
                complete_history={str(delay): {str(width): all(
                    end - (delay+j)*MINUTE in values for j in range(width))
                    for width in (30,60,120)} for delay in (0,10,20,40)})


if __name__ == "__main__":
    result = probe()
    dest = HERE / "receipts"
    dest.mkdir(exist_ok=True)
    stamp = datetime.fromisoformat(result["requested_at"]).strftime("%Y%m%dT%H%M%S")
    with (dest / f"{stamp}.json").open("x") as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps(result))
