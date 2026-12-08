"""Compare two observations of a target timestamp, a radar pixel and a collocated gauge."""

import csv
import gzip
import json
from collections import Counter
from datetime import datetime
from functools import lru_cache

from panels import HERE, MIN, TZ
from predictors import RADAR_FOLDERS, ENRICHED, index_images
from models import CENTER, HALF_INPUT, image_fields, pixel, UnsupportedFrame
from observations import load_minutes
from second_station import inland_observations


def main():
    stations = {
        "coast": ((32.0580, 34.7588), load_minutes(HERE / "cache/gauge")),
        "inland": ((32.0073, 34.8138), inland_observations(("february", "november"))),
    }
    # This coverage is explicitly a secondary diagnostic, because the original design only required input scans.
    files = index_images((*RADAR_FOLDERS, *ENRICHED, HERE / "cache/radar"))

    @lru_cache(maxsize=64)
    def observation(stamp):
        if stamp not in files:
            return None
        try:
            return image_fields(files[stamp])[0]
        except UnsupportedFrame:
            return None

    counts = {}
    with gzip.open(HERE / "predictions.csv.gz", "rt") as f:
        for r in csv.DictReader(f):
            if r["split"] not in ("february", "november") or (
                r["age"],
                r["horizon"],
                r["model"],
            ) != ("10", "15", "reference"):
                continue
            t = datetime.strptime(r["scan"], "%Y%m%d%H%M").replace(tzinfo=TZ) + 25 * MIN
            echo = observation(t.strftime("%Y%m%d%H%M"))
            for name, (latlon, gauge) in stations.items():
                groups = counts.setdefault(
                    r["split"] + "/" + name, {"raw": Counter(), "weighted": Counter()}
                )
                if echo is None or t not in gauge:
                    field = "missing"
                else:
                    x, y = pixel(*latlon)
                    radar = bool(
                        echo[y - CENTER[1] + HALF_INPUT, x - CENTER[0] + HALF_INPUT]
                    )
                    field = ("echo" if radar else "clear") + (
                        "_wet" if gauge[t] > 0 else "_dry"
                    )
                groups["raw"][field] += 1
                groups["weighted"][field] += int(r["w"])
    (HERE / "label-audit.json").write_text(json.dumps(counts, indent=1))
    for key, v in counts.items():
        print(key, dict(v["raw"]))


if __name__ == "__main__":
    main()
