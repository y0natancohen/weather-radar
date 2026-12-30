"""Ask IMS for missing windows on the existing historical issue schedule."""

import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "32-maximum"))
import gauge


def check(root, panels, coast):
    gauge.CACHE = root / "minutes"
    days = {datetime(2026, 12, 9)}
    for file in (panels / "train.npz", coast):
        with np.load(file) as data:
            i, h = np.where(data["labels"] < 0)
            for minute in data["issue"][i] + np.array([0, 15, 30, 60])[h]:
                dt = datetime.fromtimestamp(int(minute) * 60, gauge.WINTER)
                days.add(datetime(dt.year, dt.month, dt.day))
    for day in sorted(days):
        gauge.fetch((day - timedelta(minutes=5), day + timedelta(days=1, minutes=5)))
        print(day.date(), flush=True)


if __name__ == "__main__":
    check(*map(Path, sys.argv[1:]))
