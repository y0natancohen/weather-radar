"""Offline intervention through the direct grid, shared cache and quarter-weight compiler."""

from collections import Counter
from datetime import UTC, datetime
from hashlib import sha256
from importlib import import_module
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

replay = import_module("research.71-availability.replay")
SLOTS, epoch, grid, scans = replay.SLOTS, replay.epoch, replay.grid, replay.scans
from serving.public import publish


class AvailabilityTest(unittest.TestCase):
    def test_receipts_at_cutoff_only(self):
        issue = epoch("10:10")
        times = {t: issue for t in range(issue - 2400, issue, 300)}
        for age in (10, 15, 20, 25):
            self.assertEqual(replay.youngest_minutes(issue, times), age)
            times[issue - age * 60] += 1
        self.assertIsNone(replay.youngest_minutes(issue, times))

    def test_reader_boundaries(self):
        issue = SLOTS.stop - 1800
        self.assertEqual(replay.visibility({issue: issue}, 900),
                         dict(fresh=361, delayed=539, expired=900))
        self.assertEqual(replay.visibility({issue: issue}, 1800), dict(fresh=361, delayed=1439))

    def test_nested_errors_and_prior_grid_return(self):
        issue = epoch("10:05")
        stamp = epoch("09:55")
        time = "10:05:48.100000"
        coast = ["in station_rows", "ConnectionError: curl transport failure 28",
                 "in radar_frame", "ConnectionError: curl transport failure 28",
                 f"serving.collect_sources.DataUnavailable: IMS radar transport failure for {stamp}"]
        events = [f"WARNING:root:IMS radar unavailable for 2026-12-18T10:05:00+00:00: Radar scan {stamp} retry due",
                  "2026-12-18T10:00:00+00:00"]
        capture = {"coast-client": {"hits": [(time, line) for line in coast]},
                   "grid": {"hits": [(time, line) for line in events]}}
        result = replay.attempts(capture, issue)
        self.assertEqual(result["coast_errors"], [(time, "station", "timeout"), (time, "09:55:00", "timeout")])
        self.assertEqual(result["grid_events"], [(time, "10:05:00", "09:55:00", "retry_due"),
                                                (time, "returned", "10:00:00")])
        self.assertEqual(replay.attempts(capture, issue-300)["grid_events"], [])

    def test_persistent_missing_scan(self):
        first, second = epoch("09:55"), epoch("10:20")
        healthy = self.simulate(set())
        self.assertEqual(set(healthy), set(SLOTS))
        for blocked in ({first}, {second}, {first, second}):
            with self.subTest(blocked=blocked):
                affected = {i for t in blocked for i in range(t + 600, t + 1501, 300)}
                expected = {i: digest for i, digest in healthy.items() if i not in affected}
                self.assertEqual(self.simulate(blocked), expected)

    def simulate(self, blocked):
        wet = replay.ROOT / "research/32-maximum/backfill-cache"
        bodies = [(wet / f"2024020518{minute}.png").read_bytes() for minute in (25, 30, 35, 40)]
        urls = {grid.ims.IMS + name: int(stamp.timestamp()) for i in SLOTS
                for stamp, name in grid.live.frame_schedule(datetime.fromtimestamp(i, UTC))}

        requests = Counter()

        def download(url, timeout):
            stamp = urls[url]
            requests[stamp] += 1
            if stamp in blocked:
                raise grid.ims.ProviderError(404, None)
            return bodies[stamp // 300 % len(bodies)], {}

        issued = {}
        with (tempfile.TemporaryDirectory() as directory, self.assertLogs(level="WARNING"),
              patch.object(grid.ims, "download", download), patch.object(grid, "datetime") as clock,
              patch.object(grid.time, "time") as current):
            data = Path(directory)
            for issue in SLOTS:
                for delay in range(5, 300, 60):
                    current.return_value = issue + delay
                    clock.now.return_value = datetime.fromtimestamp(issue + delay, UTC)
                    try:
                        if grid.refresh(data / "grid.json") == issue:
                            break
                    except grid.live.RadarUnavailable:
                        self.assertTrue(blocked.intersection(scans(issue)))
                snapshot = publish.build(data, issue + max(delay, 120))
                self.assertEqual(snapshot["model"], "quarter82_spatial")
                self.assertEqual(snapshot["scan_time"], snapshot["issue_time"] - 600)
                digest = sha256((data / "champion.json").read_bytes()).hexdigest()
                if snapshot["issue_time"] == issue:
                    issued[issue] = digest
                else:
                    self.assertEqual(snapshot["issue_time"], max(issued))
                    self.assertEqual(digest, issued[max(issued)])
        for stamp in blocked:
            self.assertEqual(requests[stamp], 20)
        return issued
