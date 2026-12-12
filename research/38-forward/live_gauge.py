"""Minute observations at IMS Tel Aviv Coast for the five-class forward test."""
from datetime import UTC, datetime, timedelta, timezone
from hashlib import sha256
import json
import math
import subprocess


STATION = "299"
ENDPOINT = f"https://ims.gov.il/en/envista_station_data_time_range/{STATION}/Rain_1_min"
WINTER = timezone(timedelta(hours=2))


def _observations(body, first, last, received):
    readings = {}
    for row in json.loads(body)["data"]["records"]:
        stamp = datetime.fromisoformat(row["orig_winter_date"])
        if row["sid"] != STATION or stamp.second or stamp.microsecond or stamp.utcoffset() not in (
            timedelta(hours=2), timedelta(hours=3)
        ):
            raise ValueError("Unexpected station, timezone or timestamp in IMS rain observations")
        # IMS reports winter wall time year-round, even when the suffix says +03.
        minute = int(stamp.replace(tzinfo=WINTER).timestamp()) // 60
        if not first <= minute <= last:
            raise ValueError("Gauge response is outside the requested UTC minute range")
        value = row["Rain_1_min"]
        if value is None or value == "-":
            continue
        if minute > received.timestamp() // 60:
            raise ValueError("Rain observation is dated after its receipt")
        if (type(value) not in (int, float) or not math.isfinite(value) or value < 0
                or not math.isclose(round(value * 10), value * 10, abs_tol=1e-8)):
            raise ValueError(f"Invalid gauge increment at UTC minute {minute}")
        if minute in readings and readings[minute] != value:
            raise ValueError(f"Conflicting rain observations at UTC minute {minute}")
        readings[minute] = float(value)
    return readings


def fetch(first: int, last: int, *, downloader=None) -> tuple[dict[int, float], dict]:
    """Fetch an inclusive range of UTC epoch minutes, recording its publication evidence."""
    if first > last or last - first >= 1440:
        raise ValueError("One gauge request must span 1 to 1440 minutes")
    lo, hi = [datetime.fromtimestamp(m * 60, WINTER) for m in (first, last + 1)]
    url = f"{ENDPOINT}/{lo:%Y%m%d%H%M}/{hi:%Y%m%d%H%M}/1/W/C/M/W"
    requested = datetime.now(UTC)
    body = downloader(url) if downloader is not None else subprocess.run(
        ["/usr/bin/curl", "-4", "--fail", "--silent", "--show-error", "--location",
         "--connect-timeout", "5", "--max-time", "15", url],
        check=True, stdout=subprocess.PIPE,
    ).stdout
    received = datetime.now(UTC)
    readings = _observations(body, first, last, received)
    return readings, dict(station=STATION, url=url, requested_at=requested.isoformat(),
                          received_at=received.isoformat(), first=first, last=last,
                          n=len(readings), sha256=sha256(body).hexdigest())


def features(readings, issue):
    """Historical gauge features use a full hour ending 20 minutes before issue."""
    end = issue - 20
    minutes = range(end - 59, end + 1)
    if any(m not in readings for m in minutes):
        return [0., 0., 0., 1.]
    latest = next((m for m in reversed(minutes) if readings[m] > 0), None)
    return [sum(readings[m] for m in range(end - 14, end + 1)),
            sum(readings[m] for m in minutes), 61 if latest is None else end - latest, 0.]


def label(readings, target):
    """Return the gauge class at the target minute after its centered window is observed."""
    minutes = range(target - 2, target + 3)
    if any(m not in readings for m in minutes):
        return None
    if readings[target] == 0:
        return 0
    ticks = sum(round(readings[m] * 10) for m in minutes)
    if ticks <= 2:
        return ticks
    return 3 if ticks <= 6 else 4
