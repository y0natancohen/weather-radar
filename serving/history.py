"""Build and query a historical replay of complete Tel Aviv Coast forecast issues."""
import argparse
import calendar
from contextlib import closing
import csv
from datetime import datetime, timezone
from functools import lru_cache
import gzip
import os
from pathlib import Path
import re
import sqlite3
import tempfile
import time

from calibration import HORIZONS, horizon_models
from champion import CLASSES, predict

PAIRS = Path(__file__).resolve().parents[1] / "research/32-maximum/pairs.csv.gz"
LABELS = {label.capitalize() + (" rain" if i else ""): i for i, label in enumerate(CLASSES)}
MAX_DAYS = 7


class InvalidRange(ValueError):
    pass


def civil_date(value):
    if isinstance(value, str) and re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value):
        try:
            return datetime.strptime(value, "%Y-%m-%d").date()
        except ValueError:
            pass
    raise InvalidRange("Use a valid date in YYYY-MM-DD format.")


@lru_cache(maxsize=128)
def epoch(value):
    return calendar.timegm(time.strptime(value, "%Y-%m-%dT%H:%M+00:00"))


def utc(seconds):
    return datetime.fromtimestamp(seconds, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def archive_rows(source):
    for row in csv.DictReader(source):
        if row["scan_age_minutes"] != "10" or row["lead_minutes"] not in ("15", "30", "60"):
            continue
        issue = epoch(row["issue_utc"])
        lead = int(row["lead_minutes"])
        if issue % 300 or epoch(row["scan_utc"]) != issue-600 or epoch(row["target_utc"]) != issue+60*lead:
            raise ValueError("Archive issue, scan and target clocks disagree")
        growth = float(row["growth"])
        if not 0 <= growth <= 1:
            raise ValueError("Invalid archived radar feature")
        yield (issue, lead, growth, LABELS[row["class"]], time.strftime("%Y-%m-%d", time.localtime(issue)))


def build(path, pairs=PAIRS):
    """Offline build in a dedicated process; use the OS timezone database even on 3.6."""
    if not Path("/usr/share/zoneinfo/Asia/Jerusalem").is_file():
        raise RuntimeError("Install OS timezone data for Asia/Jerusalem")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    previous_zone = os.environ.get("TZ")
    with tempfile.NamedTemporaryFile(dir=str(path.parent), delete=False) as f:
        temp = Path(f.name)
    try:
        os.environ["TZ"] = "Asia/Jerusalem"
        time.tzset()
        with closing(sqlite3.connect(str(temp))) as db, db, gzip.open(str(pairs), "rt") as stream:
            db.execute("CREATE TABLE samples (issue INTEGER,lead INTEGER,growth REAL NOT NULL,"
                       "label INTEGER NOT NULL,day TEXT NOT NULL,PRIMARY KEY(issue,lead)) WITHOUT ROWID")
            db.executemany("INSERT INTO samples VALUES(?,?,?,?,?)", archive_rows(stream))
            db.execute("DELETE FROM samples WHERE issue IN "
                       "(SELECT issue FROM samples GROUP BY issue HAVING count(*)<>3)")
            if db.execute("SELECT 1 FROM samples LIMIT 1").fetchone() is None:
                raise ValueError("Archive contains no complete forecast issues")
            db.execute("CREATE INDEX by_day ON samples(day,issue,lead)")
        temp.replace(path)
    finally:
        if previous_zone is None:
            del os.environ["TZ"]
        else:
            os.environ["TZ"] = previous_zone
        time.tzset()
        if temp.exists():
            temp.unlink()


@lru_cache(maxsize=1)
def _parameters():
    return horizon_models()


def query(path, start, end):
    """Read complete issues for an inclusive Israel-local calendar range."""
    span = (civil_date(end) - civil_date(start)).days + 1
    if not 1 <= span <= MAX_DAYS:
        raise InvalidRange("Choose one to seven consecutive days, earliest date first.")
    frames = []
    last_issue = None
    uri = Path(path).resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        for issue, lead, growth, label in db.execute(
            "SELECT issue,lead,growth,label FROM samples WHERE day BETWEEN ? AND ? ORDER BY day,issue,lead",
            (start, end)
        ):
            if issue != last_issue:
                frames.append(dict(issued_at=utc(issue), scan_at=utc(issue-600), classes=CLASSES, forecasts=[]))
                last_issue = issue
            probabilities = predict(_parameters()[lead], growth)["probabilities"]
            frames[-1]["forecasts"].append(dict(lead_minutes=lead, target_at=utc(issue+lead*60),
                                                 experimental=lead != 15, probabilities=probabilities,
                                                 observed=CLASSES[label]))
    return dict(frames=frames, classes=CLASSES)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, required=True, metavar="DATABASE")
    build(parser.parse_args().build)
