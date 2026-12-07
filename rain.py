"""Small AccuWeather MinuteCast field test. Run with uv run rain.py."""
import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent
LOCAL = ZoneInfo("Asia/Jerusalem")


def log(message):
    line = f"{datetime.now(LOCAL):%Y-%m-%d %H:%M:%S %Z} | {message}"
    with (ROOT / "rain.log").open("a", encoding="utf-8") as stream:
        print(line, file=stream)
    print(line, flush=True)


def forecast_row(payload):
    def at(minute):
        for segment in payload["Summaries"]:
            if segment["StartMinute"] <= minute <= segment["EndMinute"]:
                kind = segment["Type"]
                if not kind:
                    return "unknown"
                return "dry" if kind.casefold() == "no precipitation" else kind
        return "unknown"

    outlook = " | ".join(f"{label}={at(m)}" for label, m in
                         [("now", 0), ("+10m", 10), ("+15m", 15), ("+30m", 30)])
    return f"AccuWeather forecast | {outlook} | {payload['Summary']['Phrase']}"


def api_key():
    if os.environ.get("ACCUWEATHER_API_KEY"):
        return os.environ["ACCUWEATHER_API_KEY"]
    if sys.platform == "darwin":
        result = subprocess.run(["security", "find-generic-password", "-s",
                                 "weather-radar-accuweather", "-w"], capture_output=True, text=True)
        if result.returncode == 0 and result.stdout.strip():
            return result.stdout.strip()
    raise SystemExit("MinuteCast key needed. Set ACCUWEATHER_API_KEY or use the Keychain entry in README.md.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checks", type=int, choices=range(1, 51), default=12, metavar="1..50")
    parser.add_argument("--observe", choices=["rain", "dry"], help="Record what you see and exit.")
    args = parser.parse_args()
    if args.observe:
        log(f"observed | {args.observe}")
        return
    key = api_key()
    location = json.loads((ROOT / ".location.json").read_text())
    query = urlencode({"q": f"{location['latitude']:.3f},{location['longitude']:.3f}"})
    req = Request("https://dataservice.accuweather.com/forecasts/v1/minute?" + query,
                  headers={"Authorization": f"Bearer {key}"})
    for check in range(args.checks):
        started = time.monotonic()
        try:
            with urlopen(req, timeout=20) as response:
                log(forecast_row(json.load(response)))
        except HTTPError as error:
            log(f"forecast unavailable | HTTP {error.code}")
            if error.code < 500 or check == args.checks - 1:
                raise SystemExit(1) from error
        except (TimeoutError, URLError, ConnectionError) as error:
            log(f"forecast unavailable | {type(error).__name__}")
            if check == args.checks - 1:
                raise SystemExit(1) from error
        if check + 1 < args.checks:
            time.sleep(max(0, 300 - (time.monotonic() - started)))


if __name__ == "__main__":
    main()
