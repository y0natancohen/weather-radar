from contextlib import redirect_stdout
from datetime import timezone
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import prospective as p
import record_live
from source_store import Record


class ProspectiveTest(unittest.TestCase):
    start = 1800000000 // p.DAY * p.DAY

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.store = p.SourceStore(Path(self.directory.name))

    def test_municipal_labels_cannot_change_coast_gain(self):
        issue = self.start
        model = dict(protocol=p.PROTOCOL, training_end=issue-300, fitted_at=issue-10)
        run = p.digest(model)
        rows = [[site, "all", f, d, 15, float(d)] for site in (p.COAST, "224")
                for f in (0,1) for d in (0,1)]
        self.store.save_issue("municipal-v1-"+run, issue, dict(
            issue_time=issue, published_at=issue+1, run=run, rows=rows))
        self.store.put("coast_minute", [Record("299", issue+k*60, .1)
                                        for k in range(13,18)], received=issue+1500)
        def gains():
            return p.score(self.store, model, issue, issue+300, issue+3*p.DAY)["common_case_role_gains"]
        before = gains()
        self.store.put("municipal", [Record("224", issue+1200, 0.)], received=issue+1500)
        after = gains()
        self.assertEqual(before[p.TARGET], after[p.TARGET])
        self.assertEqual(after[p.TARGET]["all/inference"]["pooled_improvement"], 1.)
        self.assertEqual(after["auxiliary_10m"]["all/inference"]["pooled_improvement"], -1.)

    def test_aliases_and_receipts(self):
        cutoff = self.start
        issue = cutoff + 1800
        self.store.put("municipal", [Record("82", cutoff, 8), Record("83", cutoff, 8),
                                      Record("224", cutoff, 0)], received=issue)
        self.store.put("station", [Record("178", cutoff, {"Rain": 8}),
                                    Record("275", cutoff-300, {"Rain": 0}),
                                    Record("275", cutoff, {"Rain": 0})], received=issue)
        self.store.put("municipal", [Record("224", cutoff, 1)], received=issue+1)
        self.assertEqual(p.signals(self.store, issue), {"224": 0, "275": 0})
        self.assertEqual(p.rain_history(self.store, cutoff, cutoff, issue+1)["224"][cutoff], 1)
        self.assertEqual(p.feature_key({"224": 1}, "224", "224", True), None)
        self.assertEqual(p.feature_key({"224": 1}, "224", None, False), None)

    def test_complete_centered_window_and_fixed_revision_clock(self):
        issue = self.start
        end = issue + 1200
        freeze = p.label_freeze(end)
        self.store.put("municipal", [Record("224", end, .2)], received=freeze)
        self.store.put("municipal", [Record("224", end, 0)], received=freeze+1)
        self.store.put("coast_minute", [Record("299", t, 0) for t in range(issue+780, issue+1020, 60)], received=end)
        self.assertIsNone(p.Labels(self.store, freeze-1).at("224", issue, 15))
        labels = p.Labels(self.store, freeze+1)
        self.assertEqual(labels.at("224", issue, 15), 1)
        self.assertIsNone(labels.at("224", issue + 300, 15))
        self.assertIsNone(labels.at(p.COAST, issue, 15))
        self.store.put("coast_minute", [Record("299", issue+1020, .1)], received=freeze)
        self.assertEqual(p.Labels(self.store, freeze).at(p.COAST, issue, 15), 1)

    def test_workflow_live_only_archive_and_policy(self):
        site = "224"
        prior = dict(ready=True, prior=.33, probabilities={})
        models = {p.model_key(labels, exclusion, lead): prior
                  for labels in (False, True) for exclusion in ("network", *p.geography()) for lead in p.LEADS}
        issue = self.start + 1800
        model = dict(protocol=1, training_end=self.start, fitted_at=self.start+60, models=models)
        self.store.put("municipal", [Record(site, self.start, .1)], received=self.start)
        with patch.object(p.time, "time", return_value=issue+20):
            result = p.shadow(self.store, model)
        rows = {tuple(row[:-1]): row[-1] for row in result["rows"]}
        self.assertEqual(rows[site,"all",1,1,15], .33)
        self.assertIsNone(rows[site,"unseen",1,1,15])
        self.assertIsNone(rows[site,"outage",1,1,15])
        self.assertIsNone(rows[site,"all",1,0,15])
        with patch.object(p.time, "time", return_value=issue+30):
            self.assertEqual(p.shadow(self.store, model), result)
        end = issue+1200
        self.store.put("municipal", [Record(site, end, .2)], received=end+3600)
        self.store.put("coast_minute", [Record("299", t, .1) for t in range(end-540,end+1,60)], received=end+3600)
        self.store.save_issue("production_coast", issue, dict(model="coast_learned_eight_group_blend", issue_time=issue,
                              archived_at=issue+20, station="coast", leads=[dict(lead_minutes=15, wet_probability=.4)]))
        report = p.score(self.store, model, issue, issue+600, p.label_freeze(end))
        self.assertEqual(report["archived_shadow_slots"], 1)
        c = report["by_station_mode_roles_lead"]["178/all/labels1/inputs0/15"]
        self.assertEqual((c["scheduled"], c["predicted"], c["policy_scored"], c["champion_scored"]), (2,0,1,1))
        self.assertAlmostEqual(c["policy_brier"], .36)
        c = report["by_station_mode_roles_lead"]["224/all/labels1/inputs1/15"]
        self.assertEqual((c["scored"], c["wet"], c["champion_scored"]), (1,1,0))
        self.assertAlmostEqual(c["brier"], .67**2)

    def test_capture_must_precede_each_actual_outcome_window(self):
        issue = self.start
        snapshot = dict(issue_time=issue, model="coast_learned_eight_group_blend", station="coast",
                        archived_at=issue+600, leads=[dict(lead_minutes=h, wet_probability=.25) for h in p.LEADS])
        self.store.save_issue("coast", issue, snapshot)
        self.assertEqual(p.champion(self.store, issue), {})
        self.store.save_issue("production_coast", issue, snapshot)
        self.assertEqual(p.champion(self.store, issue), {30: .25, 60: .25})

    def test_real_capture_accepts_fractional_seconds_and_rejects_invalid_receipts(self):
        issue = self.start
        model = "coast_learned_eight_group_blend"
        packet = dict(issue_time=issue, model=model, station="coast",
                      leads=[dict(lead_minutes=h, wet_probability=.4, active=True, model=model) for h in p.LEADS])
        folder = Path(self.directory.name)
        (folder / "coast.json").write_text(json.dumps(packet))
        with patch.object(record_live.time, "time", return_value=issue+599.875):
            self.assertEqual(record_live.capture(folder, folder)["coast"], issue)
        self.assertEqual(p.champion(self.store, issue), {h: .4 for h in p.LEADS})
        for captured, leads in ((issue+600.125, [30, 60]), (issue+1500., [60]), (issue+3300, [])):
            with patch.object(self.store, "get_issue", return_value=dict(packet, archived_at=captured)):
                self.assertEqual(list(p.champion(self.store, issue)), leads)
        for invalid in (True, False, None, "123", float("nan"), float("inf"), float("-inf"), issue-.25):
            with self.subTest(invalid=invalid):
                with patch.object(self.store, "get_issue", return_value=dict(packet, archived_at=invalid)):
                    with self.assertRaisesRegex(ValueError, "capture timestamp"):
                        p.champion(self.store, issue)

    def test_daily_freeze_calendar_ignores_held_station_and_job_delays(self):
        start = self.start
        end = start + 14*p.DAY
        # Two collectors can reach the freeze with different rainfall and different uptime.
        # Both must use the same training dates and first confirmation issue.
        for i, (ready, when) in enumerate(((0, end+7200), (6, end+2*p.DAY))):
            path = Path(self.directory.name) / f"model{i}.json"
            argv = ["prospective", "--root", self.directory.name, "daily-fit", "--model", str(path),
                    "--start", p.datetime.fromtimestamp(start, timezone.utc).isoformat()]
            sample = dict(protocol=p.PROTOCOL, training_end=end, models={}, ready_groups=ready)
            with patch.object(p.sys, "argv", argv), patch.object(p, "fit", return_value=sample) as fit:
                with patch.object(p.time, "time", return_value=end-60), redirect_stdout(io.StringIO()):
                    p.main()
                self.assertFalse(path.exists())
                fit.assert_not_called()
                with patch.object(p.time, "time", return_value=when), redirect_stdout(io.StringIO()):
                    p.main()
                    p.main()
                fit.assert_called_once()
                self.assertEqual(fit.call_args.args[1:3], (start, end))
            stored = json.loads(path.read_text())
            self.assertEqual((stored["training_end"], stored["evaluation_start"]), (end, end+p.DAY))
            self.assertEqual(stored["ready_groups"], ready)
            if not ready:
                with patch.object(p.time, "time", return_value=end+p.DAY+5):
                    self.assertTrue(all(row[-1] is None for row in p.shadow(self.store, stored)["rows"]))
            elif when > stored["evaluation_start"]:
                report = p.score(self.store, stored, end+p.DAY, end+p.DAY+300, when)
                self.assertEqual((report["scheduled_slots"], report["archived_shadow_slots"]), (1, 0))

    def test_fit_masks_unseen_before_labels_and_features(self):
        issue = self.start + 1800
        end = self.start + 3*p.DAY
        for station, source in (("224", "municipal"), ("275", "station")):
            step = 600 if station == "224" else 300
            rows = []
            for i, t in enumerate(range(self.start,self.start+3*3600,step)):
                y = int(i % 4 == 0)
                rows.append(Record(station, t, y if source == "municipal" else {"Rain": y}))
            self.store.put(source, rows, received=issue-1)
        with patch.object(p, "MIN_WET_DAYS", 1), patch.object(p, "MIN_CLASS_ISSUES", 1):
            a = p.fit(self.store, self.start, end, end)
            self.assertGreater(a["ready_groups"], 0)
            self.store.put("municipal", [Record("224", t, 10) for t in range(self.start,self.start+3*3600,600)],
                           received=issue)
            b = p.fit(self.store, self.start, end, end)
        key = p.model_key(True, "224", 15)
        self.assertTrue(a["models"][key]["ready"])
        self.assertEqual(a["models"][key], b["models"][key])
        self.assertNotEqual(a["models"][p.model_key(True, "network", 15)], b["models"][p.model_key(True, "network", 15)])
        insufficient = p.fit(self.store, self.start, end, end)
        self.assertEqual(insufficient["ready_groups"], 0)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "model.json"
            p.freeze_file(path, a)
            with self.assertRaises(FileExistsError):
                p.freeze_file(path, b)
            self.assertEqual(json.loads(path.read_text()), a)


if __name__ == "__main__":
    unittest.main()
