import gzip
import io
import json
import sqlite3
import sys
import tempfile
import unittest
from contextlib import closing
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import receipt_audit

# Research imports add serving modules with overlapping test names.
with patch.object(sys, "path", sys.path.copy()):
    from eligibility import dates, dry_boundary, dry_run, original_windows, overlap
    from eligibility_ledger import evidence, read, storm_overlap, verify


class EligibilityTests(unittest.TestCase):
    def test_calendar_keeps_whole_issues(self):
        times = np.array(
            [
                "2026-03-31T22:50",
                "2026-03-31T22:55",
                "2026-04-02T05:55",
                "2026-04-02T06:00",
                "2026-12-06T21:05",
                "2026-12-08T22:50",
                "2026-12-08T22:55",
                "2026-12-12T19:15",
                "2026-12-18T05:20",
                "2026-12-18T05:25",
            ],
            dtype="datetime64[s]",
        ).astype(int)
        role = np.array([0, 0, 0, 0, 1, 0, 0, 2, 2, 0])
        self.assertEqual(
            dates(times, role).tolist(),
            [
                "training_period",
                "april_guard",
                "april_guard",
                "benchmark_backfill",
                "benchmark_backfill",
                "benchmark_extension",
                "before_cutoff_fit",
                "during_cutoff_fit",
                "during_cutoff_fit",
                "after_cutoff_fit",
            ],
        )
        with self.assertRaisesRegex(ValueError, "Overlapping"):
            dates(np.array([0, 64 * 60]), np.array([1, 2]))

    def test_dry_day_requires_history_and_complete_observations(self):
        ticks = np.zeros(66 + 1440, dtype=int)
        earliest = (66 + 1440 + 1800) * 60
        self.assertEqual(dry_boundary(ticks, 0, 0), earliest)
        self.assertEqual(dry_run(ticks, 0, 0, earliest), 1440)
        self.assertEqual(dry_run(ticks, 0, 0, earliest - 60), 1439)
        for observation in (-1, 1):
            ticks[66] = observation
            self.assertEqual(dry_run(ticks, 0, 0, earliest), 1439)
            with self.assertRaisesRegex(ValueError, "dry day"):
                dry_boundary(ticks, 0, 0)

    def test_inventory_needs_more_minutes_than_centered_targets(self):
        gauge = np.zeros(66, dtype=int)
        gauge[35] = -1
        result = original_windows(gauge, np.array([0, 60]))
        self.assertEqual(result.shape, (2, 3, 10))
        self.assertEqual(result[0, 1, -1], -1)
        self.assertTrue((result[0, 1, 2:7] == 0).all())
        self.assertTrue((result[1] == -1).all())

    def test_overlap_uses_scan_and_target_times_and_positive_storm_ids(self):
        t = np.array([0, 5, 15, 60, 65, 90]) * 60
        flags = overlap(t, np.array([1, 1, 2, 0, -1, -1]), np.array([0, 4]))
        self.assertEqual(
            flags["shared_scan"].tolist(), [True, True, True, True, True, False]
        )
        self.assertEqual(
            flags["shared_target"].tolist(), [True, True, True, True, True, False]
        )
        self.assertEqual(
            flags["shared_storm"].tolist(), [True, True, False, False, False, False]
        )

    def test_ledger_requires_unique_matching_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "keys.csv"
            path.write_text("issue\n300\n300\n")
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                read(path)
            path.write_text("issue\n300\n")
            with self.assertRaisesRegex(ValueError, "membership"):
                verify(read(path), {600}, "receipts")

    def test_missing_input_cannot_be_resolved_by_the_calendar(self):
        row = {"calendar": "benchmark_extension", "clock": "True"}
        self.assertEqual(
            evidence(0, row, {0: {"missing": "airport"}}, {}), "missing airport"
        )
        with self.assertRaisesRegex(ValueError, "Unreviewed"):
            evidence(0, row, {0: {"missing": ""}}, {})
        row["clock"] = "False"
        self.assertEqual(
            evidence(0, row, {0: {"missing": ""}}, {}), "missing collection_record"
        )
        row.update(calendar="training_period", coverage_targets="False")
        self.assertEqual(
            evidence(0, row, {0: {"missing": ""}}, {}), "missing coverage_minutes"
        )

    def test_storm_exclusion_checks_target_times_and_gauge_gaps(self):
        ticks = np.zeros(700, dtype=int)
        ticks[500] = 1
        issues = np.array([20, 100, 500]) * 60
        proposal = {500 * 60}
        np.testing.assert_array_equal(
            storm_overlap(issues, ticks, 0, proposal), [False, True, True]
        )
        ticks[300] = -1
        np.testing.assert_array_equal(
            storm_overlap(issues, ticks, 0, proposal), [False, False, True]
        )

    def test_capture_is_read_only_and_finishes_gzip(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "source.db"
            with closing(sqlite3.connect(source)) as db:
                db.execute("CREATE TABLE sample (n INTEGER)")
            output = io.BytesIO()
            with (
                patch.object(receipt_audit, "SOURCE", source),
                patch.object(sys, "stdout", SimpleNamespace(buffer=output)),
                receipt_audit.capture_stream() as (db, stream),
            ):
                self.assertTrue(db.in_transaction)
                with self.assertRaises(sqlite3.OperationalError):
                    db.execute("INSERT INTO sample VALUES (1)")
                stream.write(b"record")
            self.assertEqual(gzip.decompress(output.getvalue()), b"record")

    def test_snapshot_failure_blocks_training_candidate(self):
        with patch.object(sys, "path", sys.path.copy()):
            from auxiliary_audit import replay_training

        with tempfile.TemporaryDirectory() as folder:
            history = Path(folder) / "history.npz"
            np.savez(
                history,
                issue=[3600],
                y=[[0, 0, 0, 0]],
                scan_time=[2100, 2400, 2700, 3000],
                scan_start=np.arange(5),
                scan_png=np.frombuffer(b"aaaa", np.uint8),
                scan_origin=["archive"] * 4,
                scan_sha256=[sha256(b"a").hexdigest().encode()] * 4,
            )
            args = SimpleNamespace(history=history, output=Path(folder) / "train.csv")
            archive = SimpleNamespace(
                images={}, extended_reports={}, readings=dict.fromkeys(range(130), 0)
            )
            rows = [{"issue_utc": "1970-01-01T01:00:00Z", "missing": ""}]
            for error in ("Unsupported scan", "Missing projection"):
                with (
                    self.subTest(error=error),
                    patch.object(
                        archive, "snapshot", create=True, side_effect=ValueError(error)
                    ),
                    self.assertRaisesRegex(ValueError, error),
                ):
                    replay_training(args, archive, rows)

    def test_audited_membership(self):
        data = json.loads(Path(__file__).with_name("eligibility.json").read_bytes())
        periods = data["periods"]
        self.assertEqual(sum(r["issues"] for r in periods.values()), 8645)
        self.assertEqual(sum(data["reference_collection"].values()), 561)
        self.assertEqual(data["evaluation_calendar"]["clock_and_inventory"], 0)
        self.assertEqual(periods["benchmark_extension"]["issues"], 589)
        for key, count in periods["benchmark_extension"].items():
            self.assertEqual(
                count,
                data["extension_clock"][key] + data["extension_missing_clock"][key],
            )
        self.assertEqual(data["extension_clock"]["wet_future"], 0)
        self.assertEqual(data["extension_missing_clock"]["heavy"], 12)
