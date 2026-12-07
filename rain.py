# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy>=1.26,<3", "pillow>=10,<13", "opencv-python-headless>=4.9,<5", "pysteps==1.19.0"]
# ///
"""Log IMS rain radar at one privately configured location every five minutes."""
import argparse
import io
import json
import math
import re
import subprocess
import time
from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
LOCAL = ZoneInfo("Asia/Jerusalem")
BASE = "https://ims.gov.il"
# The IMS viewer stretches its IMSRadar overlay between these Leaflet bounds.
WEST, EAST = 31.7662931774178858, 37.864813247553009
SOUTH, NORTH = 29.4468656950938161, 34.5318966003582659


def log(message):
    line = f"{datetime.now(LOCAL):%Y-%m-%d %H:%M:%S %Z} | {message}"
    with (ROOT / "rain.log").open("a", encoding="utf-8") as stream:
        print(line, file=stream)
    print(line, flush=True)


def mercator(lat):
    return math.asinh(math.tan(math.radians(lat)))


def radar_reading(image, lat, lon):
    if not (SOUTH < lat < NORTH and WEST < lon < EAST):
        raise ValueError("location outside IMS image")
    if image.mode != "P" or "transparency" not in image.info:
        raise ValueError("unexpected IMS image format")
    rgba = np.asarray(image.convert("RGBA"))
    alpha = rgba[:, :, 3]
    wet = alpha == 255
    if np.any((alpha != 0) & ~wet) or np.any(wet & (rgba[:, :, :3].max(axis=2) == rgba[:, :, :3].min(axis=2))):
        raise ValueError("unexpected IMS overlay colors")
    height, width = wet.shape
    top = mercator(NORTH)
    span = top - mercator(SOUTH)
    col = int((lon - WEST) / (EAST - WEST) * width)
    row = int((top - mercator(lat)) / span * height)
    if wet[row, col]:
        return "rain detected", "0 km"
    rows, cols = np.nonzero(wet)
    if not len(rows):
        return "no echo detected", "none detected in image"
    phi = np.arctan(np.sinh(top - (rows + 0.5) / height * span))
    delta_lon = np.radians(WEST + (cols + 0.5) / width * (EAST - WEST) - lon)
    home_phi = math.radians(lat)
    hav = np.sin((phi - home_phi) / 2)**2 + np.cos(phi) * math.cos(home_phi) * np.sin(delta_lon / 2)**2
    km = 12742 * math.asin(math.sqrt(float(hav.min())))
    return "no echo detected", f"{km:.1f} km"


def fetch(path):
    # The system curl uses the macOS trust store even under uv-managed Python.
    return subprocess.run(
        ["curl", "--fail", "--silent", "--show-error", "--max-time", "20", BASE + path],
        check=True, capture_output=True,
    ).stdout


FRAME_PATH = re.compile(r"/sites/default/files/ims_data/map_images/IMSRadar4GIS/IMSRadar4GIS_\d{12}_0\.png")
PRIMARY = "lk:2:0.35"
COMPARISON = "lk:nearest:0.50"


@lru_cache(maxsize=6)
def radar_bytes(path):
    if not FRAME_PATH.fullmatch(path):
        raise ValueError("IMS frame unavailable")
    return fetch(path)


def forecast_home(frames, scan, lat, lon):
    from research.models import CENTER, HALF_SCORE, fields, image_fields, pixel

    x, y = pixel(lat, lon)
    x += HALF_SCORE - CENTER[0]
    y += HALF_SCORE - CENTER[1]
    if not (0 <= x < 2*HALF_SCORE and 0 <= y < 2*HALF_SCORE):
        raise ValueError("location outside evaluated forecast area")
    by_time = {f["forecast_time"]: f for f in frames}
    past = []
    for offset in (10, 5, 0):
        key = (scan - timedelta(minutes=offset)).strftime("%Y-%m-%d %H:%M:%S")
        if key not in by_time:
            raise ValueError("missing consecutive IMS scan")
        past.append(image_fields(io.BytesIO(radar_bytes(by_time[key]["file_name"]))))
    age = time.time() - scan.timestamp()
    if not 0 <= age <= 900:
        raise ValueError("scan expired before forecast")
    lead = math.floor((age + 900) / 300 + 0.5)
    target = scan + timedelta(minutes=5*lead)
    readings = {model: ("echo" if pred[y,x] else "no echo")
                for model, _, _, pred in fields(past,[PRIMARY, COMPARISON],leads=(lead,))}
    return (f"forecast for {target:%Y-%m-%d %H:%M %Z} | primary={readings[PRIMARY]} "
            f"| previous={readings[COMPARISON]} | scan lead={5*lead} min")


def poll(lat, lon):
    scan_label = "unknown"
    try:
        frames = json.loads(fetch("/he/radar_satellite"))["data"]["types"]["IMSRadar"]
        frame = max(frames, key=lambda item: item["forecast_time"])
        scan = datetime.fromisoformat(frame["forecast_time"]).replace(tzinfo=LOCAL)
        scan_label = scan.strftime("%Y-%m-%d %H:%M %Z")
        path = frame["file_name"]
        if not FRAME_PATH.fullmatch(path):
            raise ValueError("IMS frame unavailable")
        age = time.time() - scan.timestamp()
        if not 0 <= age <= 15 * 60:
            raise ValueError("stale or future scan")
        with Image.open(io.BytesIO(radar_bytes(path))) as image:
            home, nearest = radar_reading(image, lat, lon)
    except (OSError, subprocess.CalledProcessError, ValueError, KeyError, TypeError) as exc:
        log(f"IMS scan {scan_label} | home=unknown | nearest=unknown | {exc}")
        return False
    try:
        outlook = forecast_home(frames, scan, lat, lon)
    except (OSError, subprocess.CalledProcessError, ValueError, KeyError, TypeError) as exc:
        log(f"IMS scan {scan_label} | home={home} | nearest={nearest} | forecast unavailable | {exc}")
        return False
    log(f"IMS scan {scan_label} | home={home} | nearest={nearest} | {outlook}")
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checks", type=int, help="Stop after this many checks (default: keep running).")
    parser.add_argument("--observe", choices=["rain", "dry"])
    args = parser.parse_args()
    if args.observe:
        log(f"observed | {args.observe}")
        return
    if args.checks is not None and args.checks < 1:
        parser.error("--checks must be positive")
    location = json.loads((ROOT / ".location.json").read_text())
    checks = 0
    while True:
        start = time.monotonic()
        ok = poll(location["latitude"], location["longitude"])
        checks += 1
        if checks == args.checks:
            raise SystemExit(0 if ok else 1)
        time.sleep(max(0, 300 - (time.monotonic() - start)))


if __name__ == "__main__":
    main()
