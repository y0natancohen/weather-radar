from datetime import datetime, timedelta
from pathlib import Path
import gzip, json, subprocess
from concurrent.futures import ThreadPoolExecutor

HERE = Path(__file__).resolve().parent


def fetch(bounds):
    left, right = bounds
    base = "https://ims.gov.il/en/envista_station_data_time_range/299/Rain_1_min/"
    filename = f"minute-{left:%Y%m%d%H%M}-{right:%Y%m%d%H%M}.json.gz"
    path = HERE / "cache/gauge" / filename
    if path.exists():
        return
    url = f"{base}{left:%Y%m%d%H%M}/{right:%Y%m%d%H%M}/1/W/C/M/W"
    data = subprocess.check_output(
        ["curl", "-fsSL", "--retry", "3", "--max-time", "60", url]
    )
    rows = json.loads(data)["data"]["records"]
    if not rows or any(r["sid"] != "299" for r in rows):
        raise ValueError(filename)
    tmp = path.with_suffix(".part")
    tmp.write_bytes(gzip.compress(data))
    tmp.replace(path)


if __name__ == "__main__":
    jobs = []
    for a, b in [("2026-02-01", "2026-03-01"), ("2026-11-23", "2026-12-07")]:
        a, b = map(datetime.fromisoformat, (a, b))
        while a < b:
            end = min(b, a + timedelta(days=7))
            jobs.append((a, end))
            a = end
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(fetch, jobs))
