"""Collect auxiliary weather products prospectively, independent of forecast issuance."""

from __future__ import annotations

import csv
import http.client
import io
import json
import math
import os
import re
from bisect import bisect_left
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlencode, urlsplit
from zoneinfo import ZoneInfo

from PIL import Image
from source_store import Record

INTERVALS = {"metar": 600, "infrared": 600, "gfs": 3600, "sounding": 1800}
PROVIDERS = {"metar": "aviationweather.gov", "infrared": "view.eumetsat.int",
             "gfs": "previous-runs-api.open-meteo.com", "sounding": "weather.uwyo.edu"}
VARIABLES = ("precipitation", "relative_humidity_2m", "wind_speed_10m", "cape", "cloud_cover_low")
UTC = timezone.utc

PWS_STATIONS = ("IGIVAT1", "IHERZL11", "ITELAV7")
PWS_HOST = "api.weather.com"
PWS_HEALTH_WINDOW = 7 * 86400
LOCAL = ZoneInfo("Asia/Jerusalem")
for station in PWS_STATIONS:
    INTERVALS["pws_" + station] = 900
    PROVIDERS["pws_" + station] = PWS_HOST

GFS_UNITS = dict(zip(VARIABLES, ("mm", "%", "km/h", "J/kg", "%"), strict=True))


class PartialCoverage(ValueError):
    def __init__(self, missing_hours: int, saved: int):
        self.missing_hours = missing_hours
        self.saved = saved
        super().__init__(f"GFS omitted {missing_hours} empty location-hours, saved {saved} revisions")


def api(host, path, **params):
    return "https://" + host + path + "?" + urlencode(params)


def number(value):
    if value is None:
        return None
    if type(value) not in (int, float, str):
        raise ValueError("Invalid weather measurement")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("Nonfinite weather field")
    return value


def observed_cavok(raw: str) -> bool:
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("Invalid METAR observation")
    # Only the observation describes current conditions. Match the benchmark's trend boundary.
    observation = re.split(r"\b(?:TEMPO|BECMG|NOSIG|RMK|PROB30|PROB40|FM[0-9]{4,6})\b", raw)[0].split()
    return "LLBG" in observation and "CAVOK" in observation


def airport(store, now, download):
    body, _ = download(api(PROVIDERS["metar"], "/api/data/metar", ids="LLBG", format="json", hours=2))
    observations = json.loads(body) if body else []
    if not isinstance(observations, list) or not observations:
        raise ValueError("No airport observations")

    def receipt(row: dict) -> datetime:
        if not isinstance(row, dict) or not {"icaoId", "obsTime", "receiptTime", "rawOb"} <= row.keys():
            raise ValueError("Invalid METAR record")
        if type(row["obsTime"]) is not int or not isinstance(row["receiptTime"], str):
            raise ValueError("Invalid METAR timestamps")
        timestamp = datetime.fromisoformat(row["receiptTime"])
        if timestamp.tzinfo is None:
            raise ValueError("Missing METAR receipt time zone")
        return timestamp.astimezone(UTC)

    reports = {}
    revisions = [(receipt(row), row) for row in observations]
    for received, r in sorted(revisions, key=lambda revision: revision[0]):
        stamp = r["obsTime"]
        if r["icaoId"] != "LLBG" or stamp > now + 60:
            raise ValueError("Unexpected airport observation")
        temp, dew = number(r.get("temp")), number(r.get("dewp"))
        rh = None
        if temp is not None and dew is not None:
            rh = min(100., 100 * math.exp(17.625 * dew / (243.04 + dew) - 17.625 * temp / (243.04 + temp)))
        vis = r.get("visib")
        wx = r.get("wxString")
        if wx is not None and not isinstance(wx, str):
            raise ValueError("Invalid METAR weather code")
        record = Record("LLBG", stamp, dict(
            vsby=number(str(vis).rstrip("+")) if vis is not None else None,
            visibility_lower_bound=str(vis).endswith("+"), relh=rh, sknt=number(r.get("wspd")),
            rain=int("RA" in wx or "DZ" in wx) if wx else None,
            observed_cavok=observed_cavok(r["rawOb"]),
            raw=r["rawOb"], provider_receipt=received.isoformat().replace("+00:00", "Z")))
        if stamp in reports:
            prior = reports[stamp]
            if prior.value["provider_receipt"] == record.value["provider_receipt"] and prior != record:
                raise ValueError("Conflicting METAR reports at the same receipt time")
        reports[stamp] = record
    return store.put("metar", reports.values())


def infrared(store, now, download):
    latest = (now - 1800) // 1800 * 1800
    count = 0
    for stamp in (latest, latest - 1800):
        if store.rows("infrared", stamp, stamp, now):
            continue
        iso = datetime.fromtimestamp(stamp, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        url = api(PROVIDERS["infrared"], "/geoserver/wms", SERVICE="WMS", VERSION="1.3.0",
                  REQUEST="GetMap", CRS="CRS:84", BBOX="33.75,31.55,35.35,32.65", WIDTH=160,
                  HEIGHT=112, FORMAT="image/png", STYLES="", TRANSPARENT="TRUE",
                  LAYERS="mtg_fd:ir105_hrfi", TIME=iso)
        body, headers = download(url)
        scan = re.search(r"Nearest value used: time=([\d:.TZ-]+) ISO8601", headers.get("warning", ""), re.I)
        if not scan or "(mtg_fd:ir105_hrfi)" not in headers.get("warning", "") or datetime.fromisoformat(scan[1].replace("Z", "+00:00")).timestamp() != stamp:
            raise ValueError("Unverified satellite image time")
        with Image.open(io.BytesIO(body)) as im:
            if im.format != "PNG" or im.size != (160, 112):
                raise ValueError("Unexpected satellite grid")
            rgba = im.convert("RGBA")
            red, green, blue, alpha = rgba.split()
            if alpha.getextrema()[0] != 255 or not red.tobytes() == green.tobytes() == blue.tobytes():
                raise ValueError("Incomplete or unrecognized infrared brightness tile")
        store.tile("infrared", "mtg_fd:ir105_hrfi", stamp, body)
        count += 1
    return count


def gfs(store, now, download):
    start = datetime.fromtimestamp(now, UTC).date()
    end = datetime.fromtimestamp(now + 86400, UTC).date()
    fields = [v + "_previous_day1" for v in VARIABLES]
    url = api(PROVIDERS["gfs"], "/v1/forecast", latitude="32.08,32.08", longitude="34.78,34.40",
              models="gfs_seamless", hourly=",".join(fields), start_date=start, end_date=end,
              cell_selection="nearest", timezone="GMT")
    body, _ = download(url)
    results = json.loads(body)
    if not isinstance(results, list) or len(results) != 2:
        raise ValueError("Expected both GFS locations")
    records = []
    missing_hours = 0
    for (point, target_lon), result in zip((("onshore", 34.78), ("offshore", 34.40)), results, strict=True):
        if not isinstance(result, dict) or not all(
            isinstance(result[k], dict) for k in ("hourly_units", "hourly")
        ):
            raise ValueError("Invalid GFS location")
        if any(
            type(result[k]) not in (int, float) or not math.isfinite(result[k])
            for k in ("latitude", "longitude", "utc_offset_seconds")
        ):
            raise ValueError("Invalid GFS coordinates or timezone")
        if abs(result["latitude"]-32.08) > .2 or abs(result["longitude"]-target_lon) > .2 or result["utc_offset_seconds"]:
            raise ValueError("Unexpected GFS location or timezone")
        units = result["hourly_units"]
        if units["time"] != "iso8601" or any(units[v + "_previous_day1"] != GFS_UNITS[v] for v in VARIABLES):
            raise ValueError("Unexpected GFS units")
        hourly = result["hourly"]
        if any(not isinstance(hourly[k], list) for k in ("time", *fields)):
            raise ValueError("Invalid GFS hourly arrays")
        if not hourly["time"]:
            raise ValueError("Empty GFS location")
        prior_stamp = -1
        usable = False
        for label, *values in zip(hourly["time"], *(hourly[k] for k in fields), strict=True):
            if not isinstance(label, str):
                raise ValueError("Invalid GFS valid time")
            moment = datetime.fromisoformat(label)
            if moment.tzinfo is not None or moment.minute or moment.second or moment.microsecond or not start <= moment.date() <= end:
                raise ValueError("Unexpected GFS valid time")
            stamp = int(moment.replace(tzinfo=UTC).timestamp())
            if stamp <= prior_stamp:
                raise ValueError("Unordered GFS valid times")
            prior_stamp = stamp
            # A null forecast must not supersede the last usable revision for this hour.
            if all(value is None for value in values):
                missing_hours += 1
                continue
            usable = True
            records.append(Record(point, stamp, dict(model="gfs_seamless", previous_day=1,
                latitude=result["latitude"], longitude=result["longitude"], units=result["hourly_units"],
                fields=dict(zip(VARIABLES, map(number, values), strict=True)))))
        if not usable:
            raise ValueError("GFS location has no measurements")
    saved = store.put("gfs", records)
    if missing_hours:
        raise PartialCoverage(missing_hours, saved)
    return saved


def sounding(store, now, download):
    launch = (now - 210*60) // 43200 * 43200
    if store.rows("sounding", launch, launch, now):
        return 0
    label = datetime.fromtimestamp(launch, UTC).strftime("%Y-%m-%d %H:00:00")
    body, _ = download(api(PROVIDERS["sounding"], "/wsgi/sounding", datetime=label,
                           id="40179", src="FM35", type="TEXT:CSV"))
    if not body.startswith(b"time,longitude,latitude,pressure_hPa"):
        raise ValueError("Bet Dagan sounding unavailable")
    rows = list(csv.DictReader(io.StringIO(body.decode())))
    if not rows:
        raise ValueError("Empty sounding profile")
    first = rows[0]
    actual = datetime.fromisoformat(first["time"].strip())
    if actual.tzinfo is None:
        actual = actual.replace(tzinfo=UTC)
    if abs(actual.timestamp() - launch) > 90 * 60 or any(r["time"] != first["time"] for r in rows):
        raise ValueError("Unexpected sounding launch time")
    if not (31.95 <= number(first["latitude"]) <= 32.06 and 34.76 <= number(first["longitude"]) <= 34.86):
        raise ValueError("Unexpected sounding launch location")
    if not any(abs(float(r["pressure_hPa"])-850) <= 10 for r in rows if r["pressure_hPa"].strip()):
        raise ValueError("Missing 850 hPa sounding level")
    return store.put("sounding", [Record("40179", launch, {"requested_launch":label,"actual_launch":actual.isoformat(),"profile":rows})])


def pws_transport(key):
    # The provider requires a query credential. Keep it out of argv, exceptions and logs.
    def request(public_url, timeout=15):
        parsed = urlsplit(public_url)
        if (parsed.scheme, parsed.netloc, parsed.path) != ("https", PWS_HOST, "/v2/pws/observations/all/1day"):
            raise ValueError("Unexpected PWS endpoint")
        connection = http.client.HTTPSConnection(PWS_HOST, timeout=timeout)
        target = parsed.path + "?" + parsed.query + "&" + urlencode({"apiKey": key})
        try:
            connection.request("GET", target, headers={"User-Agent": "weather-radar-collector/1.0"})
            res = connection.getresponse()
            if res.status != 200:
                raise HTTPError(public_url, res.status, "PWS request failed", res.headers, None)
            body = res.read(4 * 1024 * 1024 + 1)
            if len(body) > 4 * 1024 * 1024:
                raise ValueError("Unexpected PWS response size")
            return body, dict((k.lower(), v) for k, v in res.getheaders())
        except http.client.HTTPException:
            raise ConnectionError("PWS transport failure") from None
        finally:
            connection.close()
    return request


def pws_samples(body, station, now):
    points = {}
    for row in json.loads(body)["observations"]:
        moment = datetime.fromisoformat(row["obsTimeUtc"].replace("Z", "+00:00"))
        if moment.utcoffset() is None or moment.utcoffset().total_seconds() != 0 or moment.microsecond:
            raise ValueError("Invalid PWS UTC timestamp")
        stamp = int(moment.timestamp())
        if row["stationID"] != station or stamp > now or ("epoch" in row and row["epoch"] != stamp):
            raise ValueError("Unexpected PWS station or timestamp")
        local = datetime.fromisoformat(row["obsTimeLocal"])
        expected = moment.astimezone(LOCAL)
        if (local.replace(tzinfo=None) != expected.replace(tzinfo=None) or
                (local.tzinfo is not None and local.utcoffset() != expected.utcoffset())):
            raise ValueError("Invalid PWS station local time")
        total = number(row["metric"].get("precipTotal"))
        if total is not None and total < 0:
            raise ValueError("Invalid PWS precipitation counter")
        qc = row.get("qcStatus")
        if qc is not None and (type(qc) is not int or qc not in (-1, 0, 1)):
            raise ValueError("Unrecognized PWS quality flag")
        sample = dict(observed_utc=row["obsTimeUtc"], observed_local=row["obsTimeLocal"],
                      unit="mm", precip_total=row["metric"].get("precipTotal"), qc_status=qc,
                      reported_frequency_min=number(row.get("realtimeFrequency")))
        if stamp in points and points[stamp] != sample:
            raise ValueError("Conflicting PWS observation")
        points[stamp] = sample
    if not points:
        raise ValueError("PWS returned no observations")
    return points


def pws_records(points, station, first, last_increase=None):
    stamps = sorted(points)
    records = []
    for end, stamp in enumerate(stamps):
        if last_increase is not None and last_increase < stamp - PWS_HEALTH_WINDOW:
            last_increase = None
        if stamp < first:
            continue
        sample = points[stamp]
        start = stamp - 900
        span_times = stamps[bisect_left(stamps, start):end+1]
        ticks = [stamp - offset for offset in (900, 600, 300, 0)]
        native_fifteen = (span_times == [start, stamp] and
                          all(points[t]["reported_frequency_min"] == 15 for t in span_times))
        mm = None
        quality = "missing_interval"
        if datetime.fromtimestamp(start, LOCAL).date() != datetime.fromtimestamp(stamp, LOCAL).date():
            quality = "day_boundary"
        elif native_fifteen or (all(t in points for t in ticks) and span_times[0] == start):
            span = [points[t] for t in span_times]
            amounts = [number(v["precip_total"]) for v in span]
            if any(v["qc_status"] != 1 or value is None for v, value in zip(span, amounts, strict=True)):
                quality = "invalid_observation"
            elif any(b < a for a, b in zip(amounts, amounts[1:])):
                quality = "counter_reset"
            else:
                mm = round(amounts[-1] - amounts[0], 6)
                if mm > 0:
                    last_increase = stamp
                quality = "measured" if last_increase is not None else "zero_counter_unconfirmed"
        records.append(Record(station, stamp, dict(sample, rain_mm_15min=mm, interval_quality=quality,
                                                   last_counter_increase=last_increase)))
    return records


def personal_station(store, now, download, station):
    if station not in PWS_STATIONS:
        raise ValueError("Unsupported PWS station")
    if os.environ.get("WEATHER_PWS_USE_ALLOWED") != "1" or not os.environ.get("WEATHER_PWS_KEY_FILE"):
        raise PermissionError("PWS collection requires explicit permission and a mounted API key file")
    key = Path(os.environ["WEATHER_PWS_KEY_FILE"]).read_text().strip()
    if not key:
        raise PermissionError("PWS API key file is empty")
    url = api(PWS_HOST, "/v2/pws/observations/all/1day", stationId=station,
              format="json", units="m", numericPrecision="decimal")
    body, _ = download(url, transport=pws_transport(key))
    points = pws_samples(body, station, now)
    first = min(points)
    # The rolling response loses the 15-minute history preceding its left edge.
    last_increase = None
    for record in store.rows("pws", first-PWS_HEALTH_WINDOW, first-1, now):
        if record.key != station:
            continue
        if record.observed >= first-900:
            points[record.observed] = record.value
        delta = record.value["rain_mm_15min"]
        if delta is not None and delta > 0 and record.value["interval_quality"] == "measured":
            last_increase = record.observed
    records = pws_records(points, station, first, last_increase)
    return store.put("pws", records)


def collect(name, store, now, download):
    if name.startswith("pws_") and name[4:] in PWS_STATIONS:
        return personal_station(store, now, download, name[4:])
    return {"metar": airport, "infrared": infrared, "gfs": gfs, "sounding": sounding}[name](store, now, download)
