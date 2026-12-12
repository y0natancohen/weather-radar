"""Read a bounded sample of publicly displayed station tables, one local day per page."""

import csv
import json
import subprocess
from datetime import datetime

from sources import CACHE, WINTER

STATIONS = ("IGIVAT1", "IHERZL11", "ITELAV7", "IRAMAT39")
DATES = ("2026-12-06", "2026-12-07", "2026-12-08")


def main():
    for station in STATIONS:
        session = ["agent-browser", "--session", "rain47" + station]
        try:
            for date in DATES:
                path = CACHE / f"{station}-{date}.csv"
                if path.exists():
                    continue
                url = f"https://www.wunderground.com/dashboard/pws/{station}/table/{date}/{date}/daily"
                subprocess.run(
                    [*session, "open", url], check=True, stdout=subprocess.DEVNULL
                )
                subprocess.run(
                    [
                        *session,
                        "wait",
                        "--fn",
                        "document.querySelectorAll('table')[1]?.rows.length > 2",
                    ],
                    check=True,
                    stdout=subprocess.DEVNULL,
                )
                expr = "Array.from(document.querySelectorAll('table')[1].rows).slice(1).map(r=>[r.cells[0].innerText,r.cells[9].innerText])"
                rows = json.loads(
                    subprocess.check_output([*session, "eval", expr], text=True)
                )
                parsed = []
                for time, value in rows:
                    t = datetime.strptime(
                        date + " " + time, "%Y-%m-%d %I:%M %p"
                    ).replace(tzinfo=WINTER)
                    unit = value.strip()
                    if unit in ("—", "-", ""):
                        continue
                    if unit.endswith("mm"):
                        mm = float(unit[:-2])
                    elif unit.endswith("in"):
                        mm = float(unit[:-2]) * 25.4
                    else:
                        raise ValueError(unit)
                    parsed.append([int(t.timestamp()) // 60, round(mm, 3)])
                with path.open("w") as f:
                    csv.writer(f).writerows(parsed)
        finally:
            subprocess.run([*session, "close"], check=True, stdout=subprocess.DEVNULL)


if __name__ == "__main__":
    main()
