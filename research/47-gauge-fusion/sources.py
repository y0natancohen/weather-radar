"""Download public source packets. All forecast inputs are aligned later by their issue-time cutoffs."""

import argparse
import calendar
import csv
import gzip
import io
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlencode

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / ".radar-week/47"
MONTHS = [(2025, m) for m in (1, 2, 3, 11, 12)] + [
    (2026, 2),
    (2026, 3),
    (2026, 11),
    (2026, 12),
]
WINTER = timezone(timedelta(hours=2))
SITES = {
    "coast": (32.058, 34.7588),
    "kfar": (32.13, 34.8324),
    "dagan": (32.007, 34.814),
    "ashdod": (31.8342, 34.6374),
    "hadera": (32.473, 34.882),
}
IDS = {"178": "coast", "54": "dagan", "124": "ashdod", "46": "hadera", "275": "kfar"}
NWP = (
    "precipitation",
    "relative_humidity_2m",
    "wind_speed_10m",
    "cape",
    "cloud_cover_low",
)


def packet(job):
    path, url = job
    if path.exists():
        return
    raw = subprocess.check_output(
        [
            "curl",
            "-4",
            "--fail",
            "-sSL",
            "--compressed",
            "--connect-timeout",
            "8",
            "--max-time",
            "70",
            "--retry",
            "2",
            url,
        ]
    )
    if url.startswith("https://mesonet"):
        if not raw.startswith(b"station,valid"):
            raise ValueError(f"Unexpected airport archive format: {raw[:90]!r}")
    else:
        obj = json.loads(raw)
        if not ("data" in obj or "hourly" in obj or isinstance(obj, list)):
            raise ValueError(f"Unexpected response from {url}")
    tmp = path.with_suffix(".part")
    tmp.write_bytes(gzip.compress(raw, mtime=0))
    tmp.replace(path)


def jobs():
    for year, month in MONTHS:
        start = datetime(year, month, 1)
        end = start + timedelta(days=calendar.monthrange(year, month)[1])
        if (year, month) == (2026, 12):
            end = datetime(2026, 12, 10)
        tag = start.strftime("%Y-%m")
        stamp = lambda d: d.strftime("%Y%m%d%H%M")
        base = "https://ims.gov.il/en/envista_station_all_data_time_range/275/Rain&RH&WS&WD&TD/"
        yield CACHE / f"kfar-{tag}.gz", f"{base}{stamp(start)}/{stamp(end)}/1/W/C/M/W"
        if (year, month) == (2026, 3):
            yield (
                CACHE / f"surface-{tag}.gz",
                f"https://ims.gov.il/en/envista_station_all_data_time_range/178&54&124&46/Rain&WS&WD&RH&BP/{stamp(start)}/{stamp(end)}/1/W/C/M/W",
            )
        url = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?"
        query = {
            "station": "LLBG",
            "year1": year,
            "month1": month,
            "day1": 1,
            "year2": end.year,
            "month2": end.month,
            "day2": end.day,
            "tz": "Etc/UTC",
            "format": "onlycomma",
            "missing": "M",
            "latlon": "no",
            "elev": "no",
        }
        yield (
            CACHE / f"airport-{tag}.gz",
            url
            + urlencode(
                [
                    *query.items(),
                    ("data", "wxcodes"),
                    ("data", "vsby"),
                    ("data", "relh"),
                    ("data", "sknt"),
                ]
            ),
        )
        url = "https://previous-runs-api.open-meteo.com/v1/forecast?"
        var = ",".join(v + "_previous_day1" for v in NWP)
        q = {
            "latitude": "32.08,32.08",
            "longitude": "34.78,34.40",
            "start_date": start.date(),
            "end_date": (end - timedelta(days=1)).date(),
            "models": "gfs_seamless",
            "hourly": var,
            "cell_selection": "nearest",
            "timezone": "GMT",
        }
        yield CACHE / f"gfs-{tag}.gz", url + urlencode(q)


def reuse_airport_november(archive):
    dest = CACHE / "airport-2025-11.gz"
    if dest.exists():
        return
    path = archive / "research/06-fusion/air/raw/llbg.csv"
    fields = ["station", "valid", "wxcodes", "vsby", "relh", "sknt"]
    with path.open() as f:
        rows = [r for r in csv.DictReader(f) if r["valid"].startswith("2025-11")]
    if len({r["valid"][:10] for r in rows}) != 30:
        raise ValueError("Existing LLBG archive lacks complete November date coverage")
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fields, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    tmp = dest.with_suffix(".part")
    tmp.write_bytes(gzip.compress(buf.getvalue().encode(), mtime=0))
    tmp.replace(dest)


if __name__ == "__main__":
    CACHE.mkdir(parents=True, exist_ok=True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive",
        type=Path,
        help="Reuse the project's existing November 2025 LLBG archive",
    )
    args = parser.parse_args()
    if args.archive:
        reuse_airport_november(args.archive)
    with ThreadPoolExecutor(3) as pool:
        for _ in pool.map(packet, jobs()):
            pass
