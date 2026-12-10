"""Issue the Tel Aviv Coast forecast from fresh IMS station observations and four radar scans."""

import argparse
import json
import os
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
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

MODEL = "coast_learned_eight_group_blend"
ENDPOINT = "http://127.0.0.1:8766/predict/coast"
SURFACE = ("RH", "WS", "WD", "BP", "TD")


def download(url):
    return subprocess.check_output(
        [
            "curl",
            "-fsSL",
            "--retry",
            "2",
            "--retry-max-time",
            "40",
            "--connect-timeout",
            "7",
            "--max-time",
            "20",
            url,
        ]
    )


def station_rows(start, end):
    lo = datetime.fromtimestamp(start * 60, WINTER).replace(minute=0)
    hi = datetime.fromtimestamp(end * 60, WINTER).replace(minute=0) + timedelta(hours=1)

    def fetch(ids, channels):
        url = f"https://ims.gov.il/en/envista_station_all_data_time_range/{ids}/{channels}/{lo:%Y%m%d%H%M}/{hi:%Y%m%d%H%M}/1/W/C/M/W"
        return json.loads(download(url))["data"]["records"]

    with ThreadPoolExecutor(2) as pool:
        a = pool.submit(fetch, "275", "Rain&RH&WS&WD&TD")
        b = pool.submit(fetch, "178&54&124&46", "Rain&WS&WD&RH&BP")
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
    for row in rows:
        t = minute(row["date_for_sort"])
        if not first <= t <= issue - 30 or t % 5:
            continue
        i = (t - first) // 5
        j = sites.index(IDS[row["sid"]])
        for field in ("Rain", *SURFACE):
            if row.get(field) in (None, "", "-"):
                continue
            v = float(row[field])
            if not np.isfinite(v) or (field == "Rain" and not 0 <= v <= 200):
                raise ValueError("Invalid IMS station reading")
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


def radar_inputs(issue, folder):
    def scan(age):
        t = issue - age
        stamp = scan_stamp(t)
        if stamp is None:
            raise ValueError("Ambiguous IMS scan timestamp")
        name = "IMSRadar4GIS_" + stamp + "_0.png"
        path = folder / name
        path.write_bytes(
            download(
                "https://ims.gov.il/sites/default/files/ims_data/map_images/IMSRadar4GIS/"
                + name
            )
        )
        return path

    with ThreadPoolExecutor(4) as pool:
        paths = list(pool.map(scan, OFFSETS))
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


def issue_forecast(issue, endpoint, folder):
    first = issue - issue % 10 - 260
    with ThreadPoolExecutor(3) as pool:
        stations = pool.submit(station_rows, first, issue - 30)
        coast = pool.submit(minute_gauge, first - 4, issue - 20, downloader=download)
        radar = pool.submit(radar_inputs, issue, folder)
        readings, _ = coast.result()
        data = observation_panel(issue, first, stations.result(), readings)
        projections, scans = radar.result()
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
            or not 0 <= reply["wet_probability"] <= 1
        ):
            raise ValueError("Unexpected Coast champion response")
        leads.append(dict(reply, active=slot["active"], request=slot))
    donor = np.flatnonzero(np.isfinite(data["rain"][:, net.sites.index("kfar")]))
    return {
        "kfar_latest_observed": (first + 5 * int(donor[-1])) * 60
        if len(donor)
        else None,
        "issue_time": issue * 60,
        "station": "coast",
        "model": MODEL,
        "leads": leads,
        "station_cutoff": (issue - 30) * 60,
        "subset_fields": {k: sorted(v) for k, v in slot["subsets"].items()},
    }


def refresh(path, endpoint):
    issue = int(time.time()) // 300 * 5
    if path.exists():
        prior = json.loads(path.read_bytes())
        if prior["issue_time"] == issue * 60 and all(prior["subset_fields"].values()):
            return
    with tempfile.TemporaryDirectory() as folder:
        forecast = issue_forecast(issue, endpoint, Path(folder))
    if time.time() >= issue * 60 + 300:
        raise TimeoutError("Coast issue expired during acquisition")
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as out:
        json.dump(forecast, out, allow_nan=False)
    os.replace(out.name, path)
    print(
        json.dumps(
            {
                "issue_time": issue * 60,
                "subset_counts": {
                    k: len(v) for k, v in forecast["subset_fields"].items()
                },
                "model": MODEL,
            }
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--endpoint", default=ENDPOINT)
    args = parser.parse_args()
    refresh(args.output, args.endpoint)
