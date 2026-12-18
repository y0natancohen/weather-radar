"""Collect receipt-timed weather observations for the five-minute forecast publishers."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import io
import json
import logging
import math
import random
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.error import HTTPError
from zoneinfo import ZoneInfo

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "research/38-forward"), str(REPO)]
import live_gauge
from serving.source_store import Record, SourceStore

logger = logging.getLogger(__name__)

IMS = "https://ims.gov.il"
ISRAEL = ZoneInfo("Asia/Jerusalem")
# The IMS map IDs for the two official gauges (82 and 83) share physical instruments.
MUNICIPAL = frozenset("224 556 557 558 559 560 562 563 564 565 636 647".split())
INTERVALS = {"radar": 60, "coast_minute": 300, "kfar": 300, "stations": 600, "municipal": 600}
STATIONS = {
    "kfar": ("275", ("Rain", "RH", "WS", "WD", "TD")),
    "stations": ("178&54&124&46", ("Rain", "WS", "WD", "RH", "BP")),
}
RADAR_PREFIX = "/sites/default/files/ims_data/map_images/IMSRadar4GIS/IMSRadar4GIS_"


class CollectionError(RuntimeError):
    """Expected provider and scheduling failures that the poller can retry."""


class ProviderError(CollectionError):
    def __init__(self, status, retry_at=None, *, invalid_retry=False):
        super().__init__(f"Provider HTTP {status}" + (" (invalid Retry-After)" if invalid_retry else ""))
        self.invalid_retry = invalid_retry
        self.status = status
        self.retry_at = retry_at


class Deferred(CollectionError):
    """Work remains due on a later tick after a shared deadline or provider cooldown."""


class ScanDeferred(Deferred):
    """A negative cache entry applies to one scan, not to the provider."""


class DataUnavailable(CollectionError):
    """A valid feed has not supplied the requested observation yet."""


def retry_time(value, now):
    if value is None:
        return None
    if value.isdecimal():
        seconds = int(value)
        if seconds > 2**63 - now - 16:
            raise ValueError("Retry-After delay exceeds storage range")
        return now + seconds
    try:
        return int(parsedate_to_datetime(value).timestamp())
    except (ValueError, OverflowError, TypeError) as exc:
        raise ValueError("Invalid Retry-After header") from exc


def http_failure(status: int, header: str | None, now: int) -> ProviderError:
    try:
        return ProviderError(status, retry_time(header, now))
    except ValueError:
        # Preserve the HTTP status so a malformed header cannot bypass provider cooldown.
        return ProviderError(status, invalid_retry=True)


def download(url, timeout=15):
    # Headers are separated from the response body so binary tiles stay byte-for-byte intact.
    with tempfile.TemporaryDirectory() as tmp:
        headers_file = Path(tmp) / "headers"
        response = subprocess.run(
            ["curl", "--silent", "--show-error", "--location", "--compressed",
             "--connect-timeout", "7", "--max-time", str(timeout), "--dump-header", str(headers_file),
             "--user-agent", "weather-radar-collector/1.0", url],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False,
        )
        if response.returncode:
            # Paths can contain provider credentials. Record only the transport result.
            raise ConnectionError(f"curl transport failure {response.returncode}")
        last = headers_file.read_bytes().strip().split(b"\r\n\r\n")[-1]
        status, *lines = last.decode("iso-8859-1").splitlines()
        code = int(status.split()[1])
        headers = {k.lower(): v.strip() for k, v in (line.split(":", 1) for line in lines if ":" in line)}
        if not 200 <= code < 300:
            raise http_failure(code, headers.get("retry-after"), int(time.time()))
        return response.stdout, headers


def rain_amount(value):
    if isinstance(value, bool):
        raise ValueError("Invalid Boolean rain amount")
    amount = float(value)
    if not math.isfinite(amount) or not 0 <= amount <= 200:
        raise ValueError("Invalid rain amount")
    return amount


def station_records(body, group, start, now):
    ids, fields = STATIONS[group]
    sites = ids.split("&")
    result = {}
    for row in json.loads(body)["data"]["records"]:
        station = row["sid"]
        if station not in sites:
            raise ValueError("Unexpected IMS station")
        stamp = row["date_for_sort"]
        moment = datetime.strptime(stamp, "%Y%m%d%H%M").replace(tzinfo=live_gauge.WINTER)
        observed = int(moment.timestamp())
        if observed % (300 if group == "kfar" else 600):
            raise ValueError("Unexpected native station interval")
        # IMS rounds multi-station endpoint queries to whole hours.
        if not start <= observed <= now:
            continue
        data = {"sid": station, "date_for_sort": stamp}
        for field in fields:
            if row.get(field) in (None, "", "-"):
                continue
            value = row[field]
            if isinstance(value, bool) or not math.isfinite(float(value)):
                raise ValueError("Invalid station observation")
            data[field] = rain_amount(value) if field == "Rain" else float(value)
        if len(data) > 2:
            key = (station, observed)
            if key in result and result[key] != data:
                raise ValueError("Conflicting records in one station response")
            result[key] = data
    return [Record(site, end, value) for (site, end), value in result.items()]


def municipal_records(body, now):
    result = []
    for stamp, stations in json.loads(body)["data"]["hourly_observations_map"].items():
        moment = datetime.fromisoformat(stamp)
        if moment.tzinfo is not None or moment.second or moment.microsecond or moment.minute % 10:
            raise ValueError("Unexpected municipal observation clock")
        observed = int(moment.replace(tzinfo=live_gauge.WINTER).timestamp())
        if observed > now:
            raise ValueError("Municipal observation dated after collection")
        for site in MUNICIPAL.intersection(stations):
            value = stations[site].get("Rain")
            if value not in (None, "", "-"):
                result.append(Record(site, observed, rain_amount(value)))
    return result


def store_records(store, source, records):
    if not records:
        raise DataUnavailable(f"No usable {source} observations")
    return store.put(source, records)


def verified_radar(body, stamp):
    from PIL import Image
    from research.models import image_fields
    # Pillow stops verifying when it reads the IEND header, before the final CRC.
    if not body.endswith(bytes.fromhex("0000000049454e44ae426082")):
        raise DataUnavailable(f"Invalid IMS radar for {stamp}: incomplete PNG, bytes={len(body)}")
    metadata = ""
    try:
        with Image.open(io.BytesIO(body), formats=["PNG"]) as image:
            metadata = (f" size={image.width}x{image.height} mode={image.mode}"
                        f" transparent_zero={image.info.get('transparency') == 0}")
            image.verify()
        image_fields(io.BytesIO(body))
    except (OSError, ValueError, IndexError, SyntaxError, Image.DecompressionBombError) as exc:
        raise DataUnavailable(
            f"Invalid IMS radar for {stamp}: {type(exc).__name__}, bytes={len(body)}{metadata}"
        ) from exc


def cached_radar(tile, stamp, now):
    if not tile.exists():
        return None
    header, _, body = tile.read_bytes().partition(b"\n")
    identity, _, digest = header.partition(b" ")
    if identity != str(stamp).encode():
        return None
    if not body:
        if len(digest) <= 19 and digest.isdigit() and now < int(digest) <= now + 60:
            raise ScanDeferred(f"Radar scan {stamp} retry due at {int(digest)}")
        return None
    if hashlib.sha256(identity + body).hexdigest().encode() != digest:
        logger.warning("Reacquiring corrupt radar scan %d", stamp)
        return None
    try:
        verified_radar(body, stamp)
    except DataUnavailable as exc:
        logger.warning("Reacquiring rejected scan: %s", exc)
        return None
    return body


def check_ims_cooldown(root, now):
    for folder in (root, root / "radar-fetch"):
        if (folder / "sources.sqlite3").is_file():
            provider = SourceStore(folder).poll("provider:ims.gov.il")
            if provider and provider["next_due"] > now:
                raise Deferred("IMS provider cooldown")


def ims_request(root, url, get, clock, deadline, timeout):
    check_ims_cooldown(root, clock())
    remaining = int(deadline - clock())
    if remaining < 1:
        raise Deferred("IMS acquisition deadline exceeded")
    try:
        return get(url, timeout=min(timeout, remaining))[0]
    except ProviderError as exc:
        if exc.status in (401, 403, 429) or exc.retry_at is not None:
            delay = 3600 if exc.status in (401, 403) else 60
            # Never create the auxiliary archive here. Phase 51 checks for its absence.
            cache = root / "radar-fetch"
            cache.mkdir(parents=True, exist_ok=True)
            with (cache / "provider.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                store = SourceStore(root if (root / "sources.sqlite3").is_file() else cache)
                store.extend_cooldown("provider:ims.gov.il", max(exc.retry_at or 0, int(clock()) + delay), str(exc))
        raise


def radar_frame(root, stamp, path, get, clock, deadline):
    # All three cron jobs share the download, but only the collector can issue a receipt.
    cache = root / "radar-fetch"
    cache.mkdir(parents=True, exist_ok=True)
    # One hour of slots covers the oldest candidate (35 minutes) without unbounded files.
    slot = str(stamp // 300 % 12)
    tile = cache / (slot + ".bin")
    with (cache / (slot + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        now = clock()
        cached = cached_radar(tile, stamp, now)
        if cached is not None:
            return cached

        def log_request(result):
            logger.info("radar request scan=%d start=%.3f elapsed_ms=%.0f result=%s",
                        stamp, now, (clock() - now) * 1000, result)

        try:
            body = ims_request(root, IMS + path, get, clock, deadline, 12)
            verified_radar(body, stamp)
        except (ProviderError, OSError, DataUnavailable) as exc:
            log_request(f"http_{exc.status}" if isinstance(exc, ProviderError) else type(exc).__name__)
            retry = max(int(now) + 30, (int(now) // 60 + 1) * 60)
            tile.write_bytes(f"{stamp} {retry}\n".encode())
            if isinstance(exc, OSError):
                raise DataUnavailable(f"IMS radar transport failure for {stamp}: {type(exc).__name__}") from exc
            if isinstance(exc, DataUnavailable):
                raise
            if (exc.status == 404 or 500 <= exc.status < 600) and exc.retry_at is None:
                raise DataUnavailable(f"IMS radar scan {stamp}: HTTP {exc.status}") from exc
            raise
        log_request("valid")
        digest = hashlib.sha256(str(stamp).encode() + body).hexdigest()
        tile.write_bytes(f"{stamp} {digest}\n".encode() + body)
        return body


def direct_radar(root, stamp, path, deadline):
    return radar_frame(root, stamp, path, download, time.time, deadline)


def collect_radar(store, now, get, *, clock=time.time):
    slot = now // 300 * 300
    start, end = slot - 1500, slot - 300
    cached = set()
    validated = {}
    for record in store.rows("radar", start, end, now):
        if record.key != "ims":
            continue
        digest = record.value
        if digest not in validated:
            try:
                body = store.tile_path(digest).read_bytes()
                verified_radar(body, record.observed)
                validated[digest] = hashlib.sha256(body).hexdigest() == digest
            except (FileNotFoundError, DataUnavailable):
                validated[digest] = False
            if not validated[digest]:
                logger.warning("Reacquiring missing or corrupt IMS radar tile %s", digest)
        if validated[digest]:
            cached.add(record.observed)
    wanted = set(range(start, end + 1, 300)) - cached
    if not wanted:
        return 0
    body, _ = get(IMS + "/he/radar_satellite")
    frames = json.loads(body)["data"]["types"]["IMSRadar"]
    available = {}
    invalid = False
    for row in frames:
        try:
            moment = datetime.fromisoformat(row["forecast_time"])
            if moment.tzinfo is not None or moment.microsecond:
                raise ValueError("Unexpected IMS radar clock")
        except (TypeError, ValueError, KeyError) as exc:
            logger.warning("Rejected radar timestamp: %s", type(exc).__name__)
            invalid = True
            continue
        local = moment.replace(tzinfo=ISRAEL)
        if local.replace(fold=0).utcoffset() != local.replace(fold=1).utcoffset():
            continue
        stamp = int(local.timestamp())
        if stamp not in wanted:
            continue
        expected = RADAR_PREFIX + local.strftime("%Y%m%d%H%M") + "_0.png"
        if row.get("type") != "IMSRadar4GIS" or row.get("file_name") != expected:
            logger.warning("Rejected radar identifier for %d", stamp)
            invalid = True
            continue
        available[stamp] = expected
    for stamp, path in sorted(available.items(), reverse=True):
        try:
            body = radar_frame(store.root, stamp, path, get, clock, now + 55)
        except (DataUnavailable, Deferred) as exc:
            invalid = True
            logger.warning("%s", exc)
            continue
        store.tile("radar", "ims", stamp, body)
    if invalid or not available:
        raise DataUnavailable("Waiting for usable radar frames")
    return len(available)


def collect_core(name, store, now, get, previous, clock):
    if name == "radar":
        return collect_radar(store, now, get, clock=clock)
    if name == "municipal":
        body, _ = get(IMS + "/en/hourly_observations_full/", timeout=30)
        return store_records(store, name, municipal_records(body, now))

    # Poll along the actual observation frontier. A successful HTTP fetch can contain stale gauges.
    group_ids = STATIONS[name][0].split("&") if name in STATIONS else [live_gauge.STATION]
    source = "station" if name in STATIONS else name
    earliest = now // 60 * 60 - 300 * 60
    start = earliest
    if previous and previous["last_success"]:
        rows = store.rows(source, earliest, now, now)
        newest = {key: max((r.observed for r in rows if r.key == key), default=earliest) for key in group_ids}
        start = max(earliest, min(newest.values()) - 1800)
    if name == "coast_minute":
        first, last = start // 60, now // 60 - 1
        readings, _ = live_gauge.fetch(first, last, downloader=lambda url: get(url)[0])
        return store_records(store, name, [Record("299", minute * 60, mm) for minute, mm in readings.items()])
    ids, fields = STATIONS[name]
    lo = datetime.fromtimestamp(start, live_gauge.WINTER).replace(minute=0, second=0)
    hi = datetime.fromtimestamp(now, live_gauge.WINTER).replace(minute=0, second=0) + timedelta(hours=1)
    url = f"{IMS}/en/envista_station_all_data_time_range/{ids}/{'&'.join(fields)}/{lo:%Y%m%d%H%M}/{hi:%Y%m%d%H%M}/1/W/C/M/W"
    body, _ = get(url)
    return store_records(store, source, station_records(body, name, start, now))


def run_tick(root, sources, *, get=download, clock=time.time):
    optional = None
    intervals = dict(INTERVALS)
    providers = dict.fromkeys(INTERVALS, "ims.gov.il")
    if set(sources) - INTERVALS.keys():
        import optional_sources as optional
        intervals.update(optional.INTERVALS)
        providers.update(optional.PROVIDERS)
    unknown = set(sources) - intervals.keys()
    if unknown:
        raise ValueError(f"Unknown sources: {sorted(unknown)}")
    started = int(clock())
    control = SourceStore(root)

    def lane(names):
        store = SourceStore(root)
        errors = 0
        for name in names:
            now = int(clock())
            state = store.poll(name)
            host = "provider:" + providers[name]
            cooldown = store.poll(host)
            if ((state and state["next_due"] > now) or (cooldown and cooldown["next_due"] > now)):
                continue
            previous = state["last_success"] if state else None
            if now >= started + 50:
                store.set_poll(name, now + 60, (state["failures"] if state else 0) + 1,
                               previous, "Acquisition deadline exceeded")
                logger.error("%s missed the acquisition deadline", name)
                errors += 1
                continue
            # Reserve the final two GiB for core forecasts and the host operating system.
            if (name == "municipal" or name not in INTERVALS) and shutil.disk_usage(root).free < 2 * 1024**3:
                store.set_poll(name, now + 600, 0, previous, "Low disk space")
                logger.error("%s deferred: less than two GiB free", name)
                errors += 1
                continue
            requests = 0
            bytes_received = 0

            def request(url, timeout=15, *, transport=None, host=host):
                nonlocal requests, bytes_received
                current = int(clock())
                if host == "provider:ims.gov.il":
                    check_ims_cooldown(store.root, current)
                else:
                    gate = store.poll(host)
                    if gate and gate["next_due"] > current:
                        raise Deferred("Provider cooldown")
                remaining = started + 55 - current
                if remaining <= 0:
                    raise Deferred("Acquisition deadline exceeded")
                requests += 1
                try:
                    body, headers = (transport or get)(url, timeout=min(timeout, remaining))
                except HTTPError as exc:
                    retry = exc.headers.get("Retry-After") if exc.headers else None
                    raise http_failure(exc.code, retry, int(clock())) from None
                bytes_received += len(body)
                return body, headers

            try:
                if name in INTERVALS:
                    count = collect_core(name, store, now, request, state, clock)
                else:
                    count = optional.collect(name, store, now, request)
            except (CollectionError, KeyError, ValueError, OSError) as exc:
                failed = int(clock())
                failures = (state["failures"] if state else 0) + 1
                delay = min(1800, 60 * 2 ** min(5, failures - 1))
                if name in INTERVALS:
                    delay = min(delay, 120 if name == "radar" else 300)
                # Radar absence is common shortly before the next frame is published.
                if name == "radar" and isinstance(exc, DataUnavailable):
                    delay = 60
                if isinstance(exc, ProviderError):
                    if exc.status in (401, 403):
                        delay = 3600
                    if exc.status == 429 or exc.retry_at is not None:
                        until = max(exc.retry_at or 0, failed + delay)
                        store.extend_cooldown(host, until, str(exc))
                        delay = until - failed
                if isinstance(exc, (KeyError, ValueError)):
                    delay = 900
                if isinstance(exc, CollectionError) or (
                    optional is not None and isinstance(exc, optional.PartialCoverage)
                ):
                    message = str(exc)
                else:
                    # Provider payloads, paths and URLs can contain credentials.
                    message = type(exc).__name__
                jitter = random.randint(0, 15) if delay > 60 else 0
                due = failed + delay + jitter
                if name == "radar" and isinstance(exc, DataUnavailable):
                    due = (failed // 60 + 1) * 60
                store.set_poll(name, due, failures, previous, message)
                logger.error("%s: %s; requests=%d next retry in %ds", name, message, requests, due - failed)
                errors += 1
            else:
                success = int(clock())
                interval = intervals[name]
                due = (success // interval + 1) * interval
                store.set_poll(name, due, 0, success, None)
                logger.info("%s count=%s requests=%d bytes=%d elapsed=%ds", name, count, requests, bytes_received, success - now)
        return errors

    # IMS radar and station traffic have independent slots. Optional providers share a third slot.
    lanes = [
        [name for name in sources if name == "radar"],
        [name for name in ("coast_minute", "kfar", "stations", "municipal") if name in sources],
        sorted((n for n in sources if n not in INTERVALS),
               key=lambda n: (control.poll(n) or {"next_due": 0})["next_due"]),
    ]
    with ThreadPoolExecutor(max_workers=3) as pool:
        results = [pool.submit(lane, names) for names in lanes if names]
        unexpected = [exc for job in results if (exc := job.exception()) is not None]
        if unexpected:
            raise BaseExceptionGroup("Unexpected collector failures", unexpected)
        return sum(job.result() for job in results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--sources", default=",".join(INTERVALS))
    args = parser.parse_args()
    sources = list(dict.fromkeys(args.sources.split(",")))
    logging.basicConfig(format="%(asctime)s %(levelname)s %(message)s", level=logging.INFO)
    return 1 if run_tick(args.root, sources) else 0


if __name__ == "__main__":
    sys.exit(main())
