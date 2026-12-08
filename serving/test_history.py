import csv
from datetime import datetime, timedelta, timezone
import gzip
from pathlib import Path
import sqlite3
import tempfile
import unittest

from calibration import HORIZONS, horizon_models
from champion import predict
import history


def issue_rows(issue, label="Heavy rain", horizons=HORIZONS):
    scan = issue - timedelta(minutes=10)
    return [[scan.isoformat(timespec="minutes"), issue.isoformat(timespec="minutes"),
             (issue+timedelta(minutes=h)).isoformat(timespec="minutes"), str(h), "10",
             str(h/100), label] for h in horizons]


class ArchiveTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)/"archive.sqlite3"
        self.source = Path(temp.name)/"pairs.csv.gz"
        # The UTC date differs from the Israel date in summer at this hour.
        self.issue = datetime(2026,6,1,21,5,tzinfo=timezone.utc)
        self.rows = issue_rows(self.issue) + issue_rows(self.issue+timedelta(minutes=5), horizons=(15,30))

    def build(self, rows):
        with gzip.open(str(self.source),"wt", newline="") as out:
            writer = csv.writer(out)
            writer.writerow(["scan_utc","issue_utc","target_utc","lead_minutes","scan_age_minutes","growth","class"])
            writer.writerows(rows)
        history.build(self.path, self.source)

    def test_local_day_and_all_horizon_predictions(self):
        self.build(self.rows)
        frames = history.query(self.path,"2026-06-02","2026-06-02")["frames"]
        self.assertEqual(len(frames),1)
        f = frames[0]
        self.assertEqual(f["issued_at"],"2026-06-01T21:05:00Z")
        self.assertEqual(f["scan_at"],"2026-06-01T20:55:00Z")
        self.assertEqual([r["lead_minutes"] for r in f["forecasts"]],list(HORIZONS))
        for h, row in zip(HORIZONS,f["forecasts"]):
            self.assertEqual(row["probabilities"],predict(horizon_models()[h],h/100)["probabilities"])
            self.assertAlmostEqual(sum(row["probabilities"]),1.)
            self.assertEqual(row["observed"],"heavy")
            self.assertEqual(row["experimental"],h!=15)
        self.assertEqual(history.query(self.path,"2026-06-01","2026-06-01")["frames"],[])

    def test_future_labels_cannot_change_forecasts(self):
        self.build(issue_rows(self.issue))
        previous = history.query(self.path,"2026-06-02","2026-06-02")["frames"][0]["forecasts"]
        self.build(issue_rows(self.issue, label="Dry"))
        changed = history.query(self.path,"2026-06-02","2026-06-02")["frames"][0]["forecasts"]
        for a,b in zip(previous,changed):
            self.assertEqual(a["probabilities"],b["probabilities"])
            self.assertNotEqual(a["observed"],b["observed"])

    def test_read_only_errors_and_atomic_build(self):
        with self.assertRaises(sqlite3.OperationalError):
            history.query(self.path,"2026-06-02","2026-06-02")
        self.assertFalse(self.path.exists())
        self.build(self.rows)
        before = self.path.read_bytes()
        with self.assertRaises(ValueError):
            self.build([])
        self.assertEqual(self.path.read_bytes(),before)

    def test_invalid_dates(self):
        for a,b in [("2026-02-30","2026-03-01"),("2026-6-2","2026-06-02"),
                    ("2026-12-08","2026-12-01"),("2026-12-01","2026-12-08")]:
            with self.assertRaises(history.InvalidRange):
                history.query(self.path,a,b)
