"""Issue the Tel Aviv Coast forecast from fresh IMS station observations and four radar scans."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import logging
import os
import sys
import tempfile
import time
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
from coast_packet import Network, packets
from extra_reference import LEADS, OFFSETS, projection, reference, scan_stamp
from live_gauge import WINTER
from live_gauge import fetch as minute_gauge
from panel import blank, minute
from radar_panel import extract, initialize
from sources import IDS, SITES

from serving import collect_sources as ims
from serving.source_store import SourceStore

RESEARCH = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(RESEARCH / name) for name in ("51-coast-aux-replay", "coast-transfer")]
from challenger import production_forecast
from production import motion_forecast

logger = logging.getLogger(__name__)

MODEL = "coast_learned_eight_group_blend"
ENDPOINT = "http://127.0.0.1:8766/predict/coast"
SURFACE = ("RH", "WS", "WD", "BP", "TD")


def station_download(root, url, deadline):
    for delay in (1, 2, None):
        try:
            return ims.ims_request(root, url, ims.download, time.time, deadline, 20)
        except (ims.ProviderError, ConnectionError) as exc:
            if isinstance(exc, ims.ProviderError) and (
                exc.retry_at is not None or exc.status not in (408, 500, 502, 503, 504)
            ):
                raise
            if delay is None or time.time() + delay >= deadline:
                raise
            time.sleep(delay)


def check_acquisition(*jobs: Future) -> None:
    failures = [error for job in jobs if (error := job.exception()) is not None]
    if len(failures) == 1:
        raise failures[0]
    if failures:
        raise BaseExceptionGroup("Concurrent Coast input failures", failures)


def station_rows(start, end, download):
    lo = datetime.fromtimestamp(start * 60, WINTER).replace(minute=0)
    hi = datetime.fromtimestamp(end * 60, WINTER).replace(minute=0) + timedelta(hours=1)

    def fetch(ids, channels):
        url = f"https://ims.gov.il/en/envista_station_all_data_time_range/{ids}/{channels}/{lo:%Y%m%d%H%M}/{hi:%Y%m%d%H%M}/1/W/C/M/W"
        records = json.loads(download(url))["data"]["records"]
        if not isinstance(records, list) or any(not isinstance(row, dict) for row in records):
            raise ValueError("Invalid IMS station response")
        if any(row["sid"] not in ids.split("&") for row in records):
            raise ValueError("Unexpected IMS station")
        return records

    with ThreadPoolExecutor(2) as pool:
        a = pool.submit(fetch, "275", "Rain&RH&WS&WD&TD")
        b = pool.submit(fetch, "178&54&124&46", "Rain&WS&WD&RH&BP")
        check_acquisition(a, b)
        return a.result() + b.result()


def observation_panel(issue, first, rows, readings):
    sites = list(SITES)
    n = (issue - first) // 5 + 13
    shape = (n, len(sites))
    data = {
        "names": sites,
        "xy": np.array(list(SITES.values()), np.float32),
        "steps": [5, 5, 10, 10, 10],
        "rain": blank(shape),
        "surface": blank((*shape, 5)),
        "coarse_coast": blank(n),
        "radar": blank((*shape, 20)),
        "ir": blank((*shape, 2)),
        "airport": blank((n, 5)),
        "upper": blank((n, 5)),
        "gfs": blank((n, 10)),
    }
    seen = {}
    for row in rows:
        t = minute(row["date_for_sort"])
        if not first <= t <= issue - 30:
            continue
        if t % 5:
            raise ValueError("Off-cadence IMS station observation")
        i = (t - first) // 5
        j = sites.index(IDS[row["sid"]])
        for field in ("Rain", *SURFACE):
            if row.get(field) in (None, "", "-"):
                continue
            if isinstance(row[field], bool):
                raise TypeError("Boolean IMS station reading")
            v = float(row[field])
            if not np.isfinite(v) or (field == "Rain" and not 0 <= v <= 200):
                raise ValueError("Invalid IMS station reading")
            key = (i, j, field)
            if key in seen and seen[key] != v:
                raise ValueError("Conflicting IMS station readings")
            seen[key] = v
            if field == "Rain":
                if j == 0:
                    data["coarse_coast"][i] = v
                else:
                    data["rain"][i, j] = v
            else:
                data["surface"][i, j, SURFACE.index(field)] = v
    for i in range((issue - first - 30) // 5 + 1):
        end = first + 5 * i
        ticks = [readings.get(t) for t in range(end - 4, end + 1)]
        if None not in ticks:
            data["rain"][i, 0] = sum(ticks)
    return data


def radar_inputs(issue, folder, radar_root):
    deadline = time.time() + 50
    if radar_root is not None:
        deadline = min(deadline, issue * 60 + 300)

    def scan(age):
        t = issue - age
        stamp = scan_stamp(t)
        if stamp is None:
            raise ValueError("Ambiguous IMS scan timestamp")
        name = "IMSRadar4GIS_" + stamp + "_0.png"
        path = folder / name
        url = ims.RADAR_PREFIX + stamp + "_0.png"
        path.write_bytes(ims.direct_radar(radar_root or folder, t * 60, url, deadline))
        return path

    with ThreadPoolExecutor(4) as pool:
        scans = [pool.submit(scan, age) for age in OFFSETS]
        check_acquisition(*scans)
        paths = [job.result() for job in scans]
    return radar_fields(issue, paths)


def radar_fields(issue, paths):
    _, projected = projection((issue, paths))
    if projected is None:
        raise ValueError("Unsupported IMS radar sequence")
    initialize({"coast": SITES["coast"]})
    radar = {}
    for i in (1, 3):
        t = issue - OFFSETS[i]
        _, stats = extract((t, paths[i]))
        if stats is None:
            raise ValueError("Invalid radar features")
        radar[t] = stats[0]
    return projected, radar


def fetch_inputs(issue, first, folder, radar_root):
    root = radar_root or folder
    ims.check_ims_cooldown(root, time.time())
    deadline = time.time() + 40
    if radar_root is not None:
        deadline = min(deadline, issue * 60 + 300)

    def download(url):
        return station_download(root, url, deadline)

    with ThreadPoolExecutor(3) as pool:
        stations = pool.submit(station_rows, first, issue - 30, download)
        coast = pool.submit(minute_gauge, first - 4, issue - 20, downloader=download)
        radar = pool.submit(radar_inputs, issue, folder, radar_root)
        check_acquisition(stations, coast, radar)
        readings, _ = coast.result()
        data = observation_panel(issue, first, stations.result(), readings)
        projections, scans = radar.result()
    return data, readings, projections, scans


class MissingRadar(FileNotFoundError):
    """A requested radar scan is unavailable in the receipt archive."""


def cached_inputs(issue, first, store):
    cutoff = issue * 60
    rows = [r.value for r in store.rows("station", first * 60, cutoff - 1800, cutoff)]
    readings = {
        r.observed // 60: r.value
        for r in store.rows("coast_minute", (first - 4) * 60, cutoff - 1200, cutoff)
        if r.key == "299"
    }
    if any(type(v) not in (int, float) or not np.isfinite(v) or v < 0 for v in readings.values()):
        raise ValueError("Invalid cached Coast minute gauge reading")
    if not rows or not readings:
        raise ValueError("Coast station observations unavailable at issue time")
    times = [(issue - offset) * 60 for offset in OFFSETS]
    if any(scan_stamp(t // 60) is None for t in times):
        raise ValueError("Ambiguous IMS scan timestamp")
    try:
        tiles = store.radar_tiles(times, cutoff)
    except FileNotFoundError as exc:
        raise MissingRadar(str(exc)) from exc
    projections, scans = radar_fields(issue, [path for path, _ in tiles])
    features = observation_panel(issue, first, rows, readings)
    # The hash pins the eligible revisions even if the upstream station revises history.
    encoded = json.dumps([rows, sorted(readings.items())], sort_keys=True, allow_nan=False,
                         separators=(",", ":")).encode()
    manifest = {
        "feature_version": "coast-phase49-v1",
        "as_of": cutoff,
        "station_sha256": hashlib.sha256(encoded).hexdigest(),
        "station_rows": len(rows),
        "coast_minutes": len(readings),
        "radar": [{"observed": t, "sha256": digest}
                  for t, (_, digest) in zip(times, tiles, strict=True)],
    }
    return (features, readings, projections, scans), manifest


def issue_forecast(issue, endpoint, folder, store=None, *, radar_root=None):
    first = issue - issue % 10 - 260
    if store is None:
        inputs = fetch_inputs(issue, first, folder, radar_root)
        manifest = {}
    else:
        inputs, manifest = cached_inputs(issue, first, store)
    data, readings, projections, scans = inputs
    for t, v in scans.items():
        data["radar"][(t - first) // 5, 0] = v
    net = Network(data, first)
    leads = []
    for h in LEADS:
        slot = next(packets(net, np.array([(issue - first) // 5]), h))
        probs, active, _ = reference(h, [issue], {issue: projections}, readings)
        slot.update(
            lead_minutes=h,
            reference_wet_probability=float(1 - probs[0, 0]),
            active=bool(active[0]),
        )
        req = Request(
            endpoint,
            data=json.dumps(slot, allow_nan=False).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urlopen(req, timeout=8) as res:
            reply = json.load(res)
        if (
            reply["model"] != MODEL
            or reply["station"] != "coast"
            or reply["lead_minutes"] != h
            or reply["correction_applied"] != slot["active"]
            or type(reply["wet_probability"]) not in (float, int)
            or not 0 <= reply["wet_probability"] <= 1
        ):
            raise ValueError("Unexpected Coast champion response")
        leads.append(dict(reply, active=slot["active"], request=slot))
    donor = np.flatnonzero(np.isfinite(data["rain"][:, net.sites.index("kfar")]))
    latest = (first + 5 * int(donor[-1])) * 60 if len(donor) else None
    missing_minutes = sum(t not in readings for t in range(issue - 79, issue - 19))
    gaps = []
    if missing_minutes:
        gaps.append("coast_hour_incomplete")
    if any(not row["request"]["subsets"]["kfar_peers"] for row in leads):
        if latest is None:
            gaps.append("kfar_missing")
        elif latest < (issue - 30) * 60:
            gaps.append("kfar_late")
        else:
            gaps.append("kfar_history_incomplete")
    if any(not row["request"]["subsets"]["without_coast_surface"] for row in leads):
        gaps.append("surface_missing")
    return {
        "input_health": {
            "gaps": gaps,
            "coast_missing_minutes": missing_minutes,
            "kfar_age_seconds": issue * 60 - latest if latest is not None else None,
        },
        "kfar_latest_observed": latest,
        **({"inputs": manifest} if manifest else {}),
        "issue_time": issue * 60,
        "station": "coast",
        "model": MODEL,
        "leads": leads,
        "station_cutoff": (issue - 30) * 60,
        "subset_fields": {k: sorted(v) for k, v in slot["subsets"].items()},
    }


def refresh(path, endpoint, source_cache=None, auxiliary_cache=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_name(path.name + ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return publish(path, endpoint, source_cache, auxiliary_cache)


def publish(path, endpoint, source_cache, auxiliary_cache=None):
    issue = int(time.time()) // 300 * 5
    if path.exists():
        prior = json.loads(path.read_bytes())
        if prior["issue_time"] > issue * 60:
            raise ValueError("Stored Coast forecast is ahead of the current clock")
        if prior["issue_time"] == issue * 60 and (
            source_cache is not None or auxiliary_cache is not None or all(prior["subset_fields"].values())
        ):
            return
    store = SourceStore(source_cache) if source_cache is not None else None
    forecast = None if store is None else store.get_issue("coast", issue * 60)
    if forecast is None:
        stage = "phase49"
        try:
            with tempfile.TemporaryDirectory() as folder:
                forecast = issue_forecast(issue, endpoint, Path(folder), store, radar_root=path.parent / "sources")
            if auxiliary_cache is not None:
                stage = "phase51"
                forecast = production_forecast(forecast, auxiliary_cache)
                if forecast["model"] != MODEL:
                    stage = "motion"
                    forecast = motion_forecast(forecast, auxiliary_cache)
        except (ims.CollectionError, OSError, ValueError, KeyError, TypeError) as exc:
            reason = "missing_radar" if isinstance(exc, MissingRadar) else f"{stage}_{type(exc).__name__}"
            if store is not None:
                store.record_skip("coast", issue * 60, reason)
            else:
                logger.error("Coast issue=%d failed reason=%s", issue * 60, reason)
            raise
        health = forecast["input_health"]
        unused = health.get("zero_weight", [])
        affecting = [gap for gap in health["gaps"] if gap not in unused]
        if affecting:
            logger.warning("Coast issue=%d incomplete inputs=%s", issue * 60, affecting)
        forecast["published_at"] = int(time.time())
        if forecast["published_at"] >= issue * 60 + 300:
            if store is not None:
                store.record_skip("coast", issue * 60, "deadline")
            raise TimeoutError("Coast issue expired during acquisition")
        if store is not None:
            forecast = store.save_issue("coast", issue * 60, forecast)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as out:
        tmp = Path(out.name)
        try:
            json.dump(forecast, out, allow_nan=False)
            out.flush()
            os.fsync(out.fileno())
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
    print(
        json.dumps(
            {
                "issue_time": issue * 60,
                "subset_counts": {
                    k: len(v) for k, v in forecast["subset_fields"].items()
                },
                "model": forecast["model"],
                "input_gaps": forecast["input_health"]["gaps"] if "input_health" in forecast else None,
            }
        )
    )


def compare_issue(issue_at, endpoint, source_cache):
    if issue_at % 300 or issue_at > time.time():
        raise ValueError("Expected a past five-minute issue time in epoch seconds")
    with tempfile.TemporaryDirectory() as folder:
        issue = issue_at // 60
        store = SourceStore(source_cache)
        cached = issue_forecast(issue, endpoint, Path(folder), store)
        direct = issue_forecast(issue, endpoint, Path(folder))
    leads = []
    for saved, upstream in zip(cached["leads"], direct["leads"], strict=True):
        a, b = saved["request"], upstream["request"]
        leads.append({
            "lead_minutes": saved["lead_minutes"],
            "identical_features": a["features"] == b["features"],
            "identical_subsets": a["subsets"] == b["subsets"],
            "identical_reference": a["reference_wet_probability"] == b["reference_wet_probability"],
            "identical_active": a["active"] == b["active"],
            "absolute_probability_difference": abs(saved["wet_probability"] - upstream["wet_probability"]),
        })
    return {"issue_time": issue_at, "cached_inputs": cached["inputs"], "leads": leads}


if __name__ == "__main__":
    logging.basicConfig()
    ims.logger.setLevel(logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path)
    mode.add_argument("--compare-issue", type=int, metavar="EPOCH_SECONDS")
    parser.add_argument("--endpoint", default=ENDPOINT)
    cache = parser.add_mutually_exclusive_group()
    cache.add_argument("--source-cache", type=Path, help="Read core inputs from the receipt archive")
    cache.add_argument("--auxiliary-cache", type=Path, help="Apply Phase 51 and receipt-timed radar motion to direct core inputs")
    args = parser.parse_args()
    if args.compare_issue is None:
        refresh(args.output, args.endpoint, args.source_cache, args.auxiliary_cache)
    elif args.source_cache is None:
        parser.error("--compare-issue requires --source-cache")
    else:
        print(json.dumps(compare_issue(args.compare_issue, args.endpoint, args.source_cache)))
