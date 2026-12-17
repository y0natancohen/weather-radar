from __future__ import annotations

from contextlib import ExitStack
from datetime import datetime, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import jetson
import release

OLD = "a" * 40
NEW = "b" * 40
STATE = {"active": OLD, "worker": "stable"}
NOW = datetime(2026, 12, 17, tzinfo=timezone.utc)
REPORT = {"uploaded": True, "grid": {"issued_at": NOW.isoformat(), "status": "fresh"}}
STABLE = ("stable", "main " + OLD)
UPDATED = ("updated", "main " + NEW)


class ScheduleTests(unittest.TestCase):
    def test_preserve_unrelated_jobs_and_reject_drift(self):
        serving = Path(__file__).resolve().parents[1] / "serving"
        lines = ["* * * * * unrelated"]
        for name in ("mobile", "coast-client", "production-capture", "source-collector", "public/publish"):
            text = (serving / (name + ".cron")).read_text()
            for prefix in ("$HOME/weather-radar-mobile", "$HOME/.local/share/weather-radar/coast-phase51",
                           "$HOME/.local/share/weather-radar/receipt-v1/forecast"):
                text = text.replace(prefix, jetson.PREFIX + OLD)
            lines.extend(text.splitlines()[:2 if name == "mobile" else 1])
        before = "\n".join(lines) + "\n"
        after = jetson.schedule(before, OLD, NEW)
        self.assertEqual(after.count(NEW), 6)
        self.assertEqual(jetson.schedule(after, NEW, OLD), before)
        for text in (before + lines[1] + "\n", before.replace(OLD, NEW, 1), before.replace(lines[1], "")):
            with self.assertRaises(ValueError):
                jetson.schedule(text, OLD, NEW)


class PropagationTests(unittest.TestCase):
    def test_delayed_previous_issue_is_not_a_failed_rollout(self):
        old = NOW.replace(year=2025)
        rows = [{"lead_minutes": lead} for lead in (0, 15, 30, 60)]
        public = {"model": "one", "grid": {"status": "delayed", "issued_at": old.isoformat(), "forecasts": rows}}
        with patch.object(Path, "read_text", return_value="https://example.invalid"), patch.object(release, "urlopen"), patch.object(json, "load", return_value=public):
            self.assertEqual(release.check(dict(REPORT, model="one")), old)
            public["grid"]["issued_at"] = NOW.isoformat()
            self.assertEqual(release.check(dict(REPORT, model="one"), baseline=True), NOW)
            with self.assertRaisesRegex(RuntimeError, "delayed"):
                release.check(dict(REPORT, model="one"))


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.path = Path(stack.enter_context(TemporaryDirectory()))
        stack.enter_context(patch.object(release, "STATE", self.path / "state.json"))
        for name in ("github", "head", "device", "cloud", "worker", "check", "identity", "stage"):
            setattr(self, name, stack.enter_context(patch.object(release, name)))
        self.run_data = dict(id=5, head_sha=NEW, event="push", head_branch="main",
                             status="completed", conclusion="success")
        self.pr = dict(merge_commit_sha=NEW, merged_at="date", base={"ref": "main"})
        self.head.return_value = NEW
        self.device.return_value = REPORT
        self.check.return_value = NOW
        self.github.side_effect = [{"workflow_runs": [self.run_data]}, [self.pr]]
        release.save(STATE)

    def test_ci_must_match_merged_main_and_latest_run(self):
        for override in (dict(head_sha=OLD), dict(event="pull_request"), dict(head_branch="topic"),
                         dict(status="queued"), dict(conclusion="failure")):
            self.github.side_effect = [{"workflow_runs": [self.run_data, dict(self.run_data, id=6, **override)]}]
            release.tick()
        self.github.side_effect = [{"workflow_runs": [self.run_data]}, [dict(self.pr, merged_at=None)]]
        release.tick()
        self.identity.assert_not_called()
        self.stage.assert_not_called()

    def test_no_repeat_or_retry_after_rollback(self):
        for state in (dict(STATE, active=NEW), dict(STATE, failed=NEW)):
            release.save(state)
            release.tick()
        self.github.assert_not_called()

    def test_superseded_release_stops_before_switch(self):
        self.head.return_value = "c" * 40
        self.worker.return_value = STABLE
        with self.assertRaisesRegex(RuntimeError, "Main changed"):
            release.release(STATE, NEW, self.path)
        self.cloud.assert_not_called()

    def test_confirm_upload_and_newer_issue_before_success(self):
        self.worker.side_effect = [STABLE, UPDATED, UPDATED]
        later = NOW.replace(minute=5)
        fresh = dict(REPORT, grid={"issued_at": later.isoformat()})
        delayed = dict(REPORT, grid=dict(REPORT["grid"], status="delayed"))
        self.device.side_effect = [REPORT, delayed, delayed, dict(fresh, uploaded=False), fresh]
        self.check.side_effect = [NOW, NOW, later]
        with patch.object(release.time, "sleep"):
            release.release(STATE, NEW, self.path)
        self.assertEqual(self.check.call_args_list[1].kwargs, {"baseline": True})
        self.assertEqual(self.check.call_args_list[2].kwargs, {})
        self.assertEqual(json.loads(release.STATE.read_text()),
                         {"active": NEW, "worker": "updated", "issued": later.isoformat()})
        self.assertEqual([call.args[0] for call in self.device.call_args_list],
                         ["prepare", "activate", "probe", "probe", "probe"])

    def test_failure_rolls_back_both_and_propagates(self):
        self.worker.side_effect = [STABLE, UPDATED, UPDATED, STABLE]
        self.device.side_effect = [REPORT, RuntimeError("bad reader"), REPORT]
        with self.assertRaisesRegex(RuntimeError, "bad reader"):
            release.release(STATE, NEW, self.path)
        self.assertEqual(self.cloud.call_args.args[1:3], ("rollback", "stable"))
        self.device.assert_called_with("restore", OLD, NEW)
        self.assertEqual(json.loads(release.STATE.read_text()), dict(STATE, failed=NEW))

    def test_recover_interrupted_release_without_new_checkout(self):
        release.save(dict(STATE, pending=NEW))
        self.worker.side_effect = [STABLE, STABLE]
        release.tick()
        self.stage.assert_not_called()
        self.device.assert_called_once_with("restore", OLD, NEW)
        self.assertEqual(json.loads(release.STATE.read_text()), dict(STATE, failed=NEW))

    def test_do_not_overwrite_unrelated_worker(self):
        self.worker.return_value = ("other", "manual deploy")
        with self.assertRaisesRegex(RuntimeError, "outside deployment"):
            release.restore(dict(STATE, pending=NEW), self.path)
        self.cloud.assert_not_called()
        self.device.assert_not_called()
