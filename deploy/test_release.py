from __future__ import annotations

from contextlib import ExitStack
from datetime import datetime
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from urllib.error import HTTPError, URLError

import install

import jetson
import release

OLD = "a" * 40
NEW = "b" * 40
STATE = {"active": OLD, "worker": "stable"}
NOW = datetime(2026, 12, 17)
REPORT = {"uploaded": True, "grid": {"issued_at": NOW.isoformat() + "Z", "status": "fresh"}}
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


class ReadinessTests(unittest.TestCase):
    def test_wait_for_process_then_for_socket(self):
        with patch.object(jetson, "reader", side_effect=[None, 32, 32]), \
                patch.object(jetson, "urlopen") as open_url, patch.object(jetson.time, "sleep") as sleep:
            response = open_url.return_value
            response.__enter__.return_value.read.return_value = b'{"model":"v7"}'
            open_url.side_effect = [URLError(ConnectionRefusedError()), response]
            self.assertEqual(jetson.read_forecast("url", NEW, True), {"model": "v7"})
            self.assertEqual(sleep.call_count, 2)

    def test_fail_fast_on_http_errors_or_steady_state_refusal(self):
        with patch.object(jetson, "reader", return_value=32), patch.object(jetson.time, "sleep") as sleep:
            for starting, error in [(True, HTTPError("url", 503, "down", {}, None)),
                                    (False, URLError(ConnectionRefusedError()))]:
                with patch.object(jetson, "urlopen", side_effect=error), self.assertRaises(URLError):
                    jetson.read_forecast("url", NEW, starting)
            sleep.assert_not_called()

    def test_bound_startup_wait_even_when_process_is_alive(self):
        with patch.object(jetson, "reader", return_value=32), \
                patch.object(jetson, "urlopen", side_effect=URLError(ConnectionRefusedError())), \
                patch.object(jetson.time, "monotonic", side_effect=[0, 29.8, 30]), \
                patch.object(jetson.time, "sleep"), self.assertRaisesRegex(TimeoutError, NEW):
            jetson.read_forecast("url", NEW, True)

    def test_stuck_old_reader_blocks_launch(self):
        with patch.object(jetson, "reader", return_value=32), patch.object(jetson.os, "kill"), \
                patch.object(jetson.time, "monotonic", side_effect=[0, 10]), \
                patch.object(jetson.subprocess, "check_call") as launch, self.assertRaises(TimeoutError):
            jetson.restart(OLD, NEW)
        launch.assert_not_called()


class PropagationTests(unittest.TestCase):
    def test_delayed_previous_issue_is_not_a_failed_rollout(self):
        old = NOW.replace(year=2025)
        rows = [{"lead_minutes": lead} for lead in (0, 15, 30, 60)]
        public = {"model": "one", "grid": {"status": "delayed", "issued_at": old.isoformat() + "Z", "forecasts": rows}}
        with patch.object(Path, "read_text", return_value="https://example.invalid"), patch.object(release, "urlopen"), patch.object(json, "load", return_value=public):
            self.assertEqual(release.check(dict(REPORT, model="one")), old)
            public["grid"]["issued_at"] = NOW.isoformat() + "Z"
            self.assertEqual(release.check(dict(REPORT, model="one"), baseline=True), NOW)
            with self.assertRaisesRegex(RuntimeError, "delayed"):
                release.check(dict(REPORT, model="one"))


class JetsonTests(unittest.TestCase):
    def test_only_exact_remote_main_can_be_polled(self):
        with patch.object(release, "run", return_value=(NEW + "\trefs/heads/main\n").encode()) as run:
            self.assertEqual(release.head(), NEW)
            self.assertEqual(run.call_args.args[-2:], (release.REMOTE, "refs/heads/main"))
            for output in ("bad refs/heads/main", NEW + " refs/heads/topic", ""):
                run.return_value = output.encode()
                with self.assertRaises(ValueError):
                    release.head()

    def test_back_off_after_rate_limit_and_raise(self):
        error = HTTPError("https://example.invalid", 403, "limit",
                          {"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": "250"}, None)
        with TemporaryDirectory() as directory, patch.object(release, "ROOT", Path(directory)), \
                patch.object(release.time, "time", return_value=100), patch.object(release, "urlopen", side_effect=error):
            with self.assertRaises(HTTPError):
                release.github("test")
            self.assertEqual((Path(directory) / "retry-at").read_text(), "250")

    def test_install_can_resume_but_never_overwrite(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "state.json"
            install.install_file(path, b"first")
            install.install_file(path, b"first")
            with self.assertRaises(FileExistsError):
                install.install_file(path, b"different")
            self.assertEqual(path.read_bytes(), b"first")

    def test_no_handoff_of_pending_state(self):
        with self.assertRaisesRegex(ValueError, "completed deployment"):
            install.validate(dict(STATE, pending=NEW))

    def test_stage_preserves_worker_unless_inputs_change(self):
        with TemporaryDirectory() as directory, patch.object(jetson, "ROOT", Path(directory)), \
                patch.object(release, "ROOT", Path(directory)), patch.object(release, "run") as run:
            (Path(directory) / "releases").mkdir()
            run.side_effect = [b"", b"", b"", b"", b"", b""]
            self.assertIsNone(release.stage(OLD, NEW))
            run.side_effect = [b"", b"", b"", b"serving/app.js"]
            self.assertEqual(release.stage(OLD, NEW), Path(directory) / "releases" / NEW / "serving/public")
            run.side_effect = [b"", b"", b"serving/champion.json"]
            with self.assertRaisesRegex(RuntimeError, "migration"):
                release.stage(OLD, NEW)

    def test_worker_update_requires_private_credentials(self):
        with TemporaryDirectory() as directory, patch.object(release, "ROOT", Path(directory)), \
                patch.object(release, "CREDENTIALS", Path(directory) / "cloudflare.env"), patch.object(release, "run") as run:
            public = Path(directory) / "serving/public"
            public.mkdir(parents=True)
            with self.assertRaises(FileNotFoundError):
                release.cloud(public, "deploy")
            release.CREDENTIALS.touch()
            release.CREDENTIALS.chmod(0o644)
            with self.assertRaises(PermissionError):
                release.cloud(public, "deploy")
            run.assert_not_called()
            release.CREDENTIALS.chmod(0o600)
            release.cloud(public, "deploy")
            args = run.call_args.args
            self.assertEqual(args[0:2], ("docker", "run"))
            self.assertIn("--env-file", args)
            self.assertNotIn(str(public.parent) + ":/app/serving", args)

    def test_timer_and_service(self):
        root = Path(__file__).resolve().parent
        self.assertIn("OnUnitInactiveSec=60s", (root / "weather-radar-release.timer").read_text())
        service = (root / "weather-radar-release.service").read_text()
        self.assertIn("Type=oneshot", service)
        self.assertIn("ExecStart=/usr/bin/python3 -u release.py", service)


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.path = Path(stack.enter_context(TemporaryDirectory()))
        stack.enter_context(patch.object(release, "STATE", self.path / "state.json"))
        stack.enter_context(patch.object(release, "ROOT", self.path))
        for name in ("github", "head", "device", "cloud", "worker", "check", "stage"):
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
        fresh = dict(REPORT, grid={"issued_at": later.isoformat() + "Z"})
        delayed = dict(REPORT, grid=dict(REPORT["grid"], status="delayed"))
        self.device.side_effect = [REPORT, delayed, delayed, dict(fresh, uploaded=False), fresh]
        self.check.side_effect = [NOW, NOW, later]
        with patch.object(release.time, "sleep"):
            release.release(STATE, NEW, self.path)
        self.assertEqual(self.check.call_args_list[1].kwargs, {"baseline": True})
        self.assertEqual(self.check.call_args_list[2].kwargs, {})
        self.assertEqual(json.loads(release.STATE.read_text()),
                         {"active": NEW, "worker": "updated", "issued": later.isoformat() + "Z"})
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
        release.save(dict(STATE, pending=NEW, deploy_worker=True))
        self.worker.side_effect = [STABLE, STABLE]
        release.tick()
        self.stage.assert_not_called()
        self.device.assert_called_once_with("restore", OLD, NEW)
        self.assertEqual(json.loads(release.STATE.read_text()), dict(STATE, failed=NEW))

    def test_do_not_overwrite_unrelated_worker(self):
        self.worker.return_value = ("other", "manual deploy")
        with self.assertRaisesRegex(RuntimeError, "outside deployment"):
            release.restore(dict(STATE, pending=NEW, deploy_worker=True), self.path)
        self.cloud.assert_not_called()
        self.device.assert_not_called()

    def test_local_release_does_not_need_worker_login(self):
        self.stage.return_value = None
        self.github.side_effect = [{"workflow_runs": [self.run_data]}, [self.pr]] * 2
        with patch.object(release, "scheduled", return_value="2026-12-17T00:05:00Z") as scheduled:
            release.tick()
        scheduled.assert_called_once_with(OLD, NEW, NOW)
        self.worker.assert_not_called()
        self.cloud.assert_not_called()
        result = json.loads(release.STATE.read_bytes())
        self.assertEqual((result["active"], result["worker"]), (NEW, "stable"))

    def test_recover_local_release_before_any_network_access(self):
        release.save(dict(STATE, pending=NEW, deploy_worker=False))
        release.tick()
        self.device.assert_called_once_with("restore", OLD, NEW)
        self.head.assert_not_called()
        self.worker.assert_not_called()
        self.github.assert_not_called()
