"""Tel Aviv Coast's measured rainfall in the one minute ending at each UTC timestamp."""
import gzip
import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

CACHE = Path(__file__).resolve().parents[1] / "06-fusion" / "surface" / "cache"
WINTER = timezone(timedelta(hours=2))


def load_minutes(extra_dir: Path | None = None, *, cache: Path = CACHE) -> dict[datetime, float]:
    """Merge archived station-299 readings and optional extra extracts in the same format."""
    paths = []
    for folder in [cache] if extra_dir is None else [cache, Path(extra_dir)]:
        extracts = sorted(folder.glob("minute-[0-9]*-[0-9]*.json.gz"))
        if not extracts:
            raise FileNotFoundError(f"No archived one-minute gauge extracts in {folder}")
        paths.extend(extracts)
    readings = {}
    for path in paths:
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            rows = json.load(stream)["data"]["records"]
        if not rows:
            raise ValueError(f"Empty gauge extract {path.name}")
        for row in rows:
            if row["sid"] != "299":
                raise ValueError(f"Unexpected station {row['sid']} in {path.name}")
            stamp = datetime.fromisoformat(row["orig_winter_date"])
            if stamp.second or stamp.microsecond or stamp.utcoffset() not in (
                timedelta(hours=2), timedelta(hours=3)
            ):
                raise ValueError(f"Invalid station timestamp {stamp}")
            # IMS documents fixed UTC+2 wall time even when its ISO suffix says +03:00.
            when = stamp.replace(tzinfo=WINTER).astimezone(timezone.utc)
            value = row["Rain_1_min"]
            if value is None:
                continue
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"Invalid rainfall {value!r} at {when}")
            if when in readings and readings[when] != value:
                raise ValueError(f"Conflicting rainfall records at {when} in {path.name}")
            readings[when] = float(value)
    return readings
