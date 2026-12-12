"""Import the observer's home chat log from stdin into the private annotation database."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
from uuid import NAMESPACE_URL, uuid5

from eyewitness import initialize, save


def epoch_ms(value):
    # Python 3.6's %z accepts offsets without a colon.
    if len(value) < 6 or value[-6] not in "+-" or value[-3] != ":":
        raise ValueError("An observation needs an explicit UTC offset")
    stamp = datetime.strptime(value[:-3] + value[-2:], "%Y-%m-%dT%H:%M:%S%z")
    return int(stamp.timestamp()) * 1000


def import_reports(db, log, home):
    if log["location"] != "home" or log["source"] != "eyewitness":
        raise ValueError("Expected a home eyewitness log")
    for episode in log["episodes"]:
        for item in episode["observations"]:
            observed = epoch_ms(item["observed_at"])
            received = epoch_ms(item["reported_at"])
            condition = item["condition"]
            if condition == "rain":
                label = item["intensity"]
                location = {"place": "home"}
            elif condition == "rain_stopped":
                label, location = "no data", None
            else:
                raise ValueError("Unknown chat observation: " + condition)
            event_id = uuid5(NAMESPACE_URL, "weather-radar/home-chat/{}/{}".format(observed, condition))
            save(db, dict(id=str(event_id), observed_at=observed, condition=label, location=location),
                 home, received, source="eyewitness_chat")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--location", type=Path, required=True)
    args = parser.parse_args()
    home = json.loads(args.location.read_text())
    initialize(args.db)
    import_reports(args.db, json.load(sys.stdin), (home["latitude"], home["longitude"]))
