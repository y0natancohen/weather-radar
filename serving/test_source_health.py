from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

import source_health as health
from source_store import Record, SourceStore


class HealthTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "sources"
        self.backup = Path(tmp.name) / "archive"
        self.store = SourceStore(self.root)

    def test_issue_coverage_uses_first_receipt_and_independent_cutoffs(self):
        issue = 30000
        for ts in range(issue - 1500, issue - 599, 300):
            self.store.tile("radar", "ims", ts, b"frame", received=ts + 10)
        # The next quartet completes two minutes after its slot.
        self.store.tile("radar", "ims", issue - 300, b"late", received=issue + 420)
        self.store.put("station", [Record("275", issue-1800, 0)], received=issue)
        self.store.put("coast_minute", [Record("299", issue-1200, 0)], received=issue+1)
        self.store.save_issue("grid", issue, {"published_at": issue + 59})
        self.store.save_issue("production_grid", issue, {"archived_at": issue + 130})
        self.store.record_skip("coast", issue, "gauge")
        with sqlite3.connect(self.store.dbpath) as db:
            report = health.window_report(db, issue, issue+600)
        self.assertEqual(report["radar_quartet"], {
            "on_time": 1, "complete_only_after_issue": 1, "incomplete_as_of_report_end": 1})
        self.assertEqual(report["production_observer"]["grid"]["common_with_candidate"], 1)
        self.assertEqual(report["production_observer"]["grid"]["first_seen_lag_p95_seconds"], 130)
        self.assertEqual(report["products"]["grid"]["scheduled"], 3)
        self.assertEqual(report["products"]["grid"]["eligible_published_within_60s"], 1)
        self.assertEqual(report["products"]["coast"]["receipt_eligible"], 0)
        self.assertEqual(report["products"]["coast"]["skipped_by_reason"], {"gauge": 1})
        self.assertEqual(report["sources"]["municipal"]["224"]["latest_valid_time"], None)

    def test_production_health_counts_distinct_issues_and_legacy_coverage(self):
        for t, gaps in ((300, ["kfar_late", "kfar_late"]), (600, []), (900, None), (1200, ["kfar_late"])):
            payload = {"archived_at": t + 10}
            if gaps is not None:
                payload["input_health"] = {"gaps": gaps}
            self.store.save_issue("production_coast", t, payload)
        result = health.status(self.root, 1, 1200)
        self.assertEqual(result["production_observer"]["coast"]["input_health"],
                         {"tracked": 2, "untracked": 1, "issues_with_gap": {"kfar_late": 1}})

    def test_freshness_is_field_clock_and_revisions_do_not_inflate_coverage(self):
        now = 30000
        for received, amount in [(now-550, 0), (now-1, 0.3)]:
            self.store.put("municipal", [Record("224", now-600, amount)], received=received)
        self.store.set_poll("municipal", now+5, 0, now, None)
        result = health.status(self.root, 1, now)
        latest = result["sources"]["municipal"]["224"]
        self.assertEqual(latest["age_seconds"], 600)
        self.assertEqual(latest["expected_times"], 6)
        self.assertEqual(latest["scheduled_times_present"], 1)
        self.assertEqual(latest["first_receipt_minus_valid_seconds_p95"], 50)
        self.assertEqual(result["current_poll_state"][0]["last_success"], now)
        self.assertGreater(result["disk"]["files_bytes"], 0)

    def test_verified_archive_restore_idempotence_history_and_failure_atomicity(self):
        t = 30000
        self.store.tile("radar", "ims", t, b"radar", received=t)
        self.store.put("municipal", [Record("224", t, 0.1)], received=t)
        self.store.save_issue("coast", t, {"published_at": t + 5, "wet_probability": .1})
        first = health.archive(self.root, self.backup)
        self.assertEqual(first, health.archive(self.root, self.backup))
        self.store.tile("infrared", "tile", t, b"ir", received=t+10)
        second = health.archive(self.root, self.backup)
        self.assertNotEqual(first, second)
        self.assertEqual(len(health.verify(self.backup, first["database_sha256"])[1]), 1)
        restored = self.root.parent / "restored"
        self.assertEqual(health.restore(self.backup, restored), second)
        copy = SourceStore(restored)
        self.assertEqual(copy.radar_tiles([t], t)[0][0].read_bytes(), b"radar")
        self.assertEqual(copy.rows("municipal", t, t, t)[0].value, .1)
        self.assertEqual(copy.get_issue("coast", t)["published_at"], t+5)
        with self.assertRaises(FileExistsError):
            health.restore(self.backup, restored)
        bad = self.store.tile("radar", "ims", t+300, b"new", received=t+300)
        self.store.tile_path(bad).write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "checksum"):
            health.archive(self.root, self.backup)
        self.assertEqual(json.loads((self.backup/"latest.json").read_text()), second)
        tile = health.tile_path(self.backup, health.verify(self.backup)[1][0])
        tile.write_bytes(b"broken archive")
        with self.assertRaisesRegex(ValueError, "checksum"):
            health.restore(self.backup, self.root.parent / "other")
        self.assertFalse((self.root.parent / "other").exists())


if __name__ == "__main__":
    unittest.main()
