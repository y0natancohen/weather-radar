import gzip
import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from observations import load_minutes


def row(clock, amount):
    return {"sid": "299", "orig_winter_date": clock, "Rain_1_min": amount}


def write(directory, name, rows):
    path = directory / f"minute-{name}.json.gz"
    with gzip.open(path, "wt") as stream:
        json.dump({"data": {"records": rows}}, stream)


class MinuteGaugeTest(unittest.TestCase):
    def test_clock_transition_duplicate_and_gap(self):
        before = row("2026-03-27T02:59:00+02:00", 0)
        after = row("2026-03-27T03:00:00+03:00", 0.2)
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            write(directory, "20260326-20260327", [before, after])
            extra = directory / "extra"
            extra.mkdir()
            write(extra, "20260327-20260328", [after, row("2026-03-27T03:01:00+03:00", None)])
            self.assertEqual(load_minutes(extra, cache=directory), {
                datetime(2026, 3, 27, 0, 59, tzinfo=timezone.utc): 0.0,
                datetime(2026, 3, 27, 1, 0, tzinfo=timezone.utc): 0.2,
            })

    def test_reject_conflicting_duplicate(self):
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            stamp = "2026-11-01T01:00:00+02:00"
            write(directory, "20261031-20261101", [row(stamp, 0)])
            write(directory, "20261101-20261102", [row(stamp, 0.1)])
            with self.assertRaisesRegex(ValueError, "Conflicting"):
                load_minutes(cache=directory)


if __name__ == "__main__":
    unittest.main()
