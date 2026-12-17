from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from record_live import observe
from test_predictor import inputs
from predictor import CHAMPION
from source_store import SourceStore


class CaptureTest(unittest.TestCase):
    def test_champion_is_archived_once_and_separately_from_experts(self):
        with tempfile.TemporaryDirectory() as folder:
            data = Path(folder)
            grid, coast = inputs()
            path = data / "champion.json"
            path.write_text(json.dumps(CHAMPION.predict(grid, coast, 1840)))
            for name, payload in (("grid", grid), ("coast", coast)):
                (data / (name + ".json")).write_text(json.dumps(payload))
            cache = data / "cache"
            self.assertEqual(observe(cache, data, None)["champion"], 1800)
            path.write_text(json.dumps(CHAMPION.predict(grid, None, 1920)))
            observe(cache, data, None)
            store = SourceStore(cache)
            self.assertEqual(store.get_issue("production_champion", 1800)["coast_cell"], [1,1])
            self.assertEqual(store.get_issue("production_grid", 1800)["model"], grid["model"])

    def test_bad_grid_keeps_timely_coast_research_packet(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            issue = int(time.time()) // 300 * 300
            model = "coast_learned_eight_group_blend"
            coast = dict(issue_time=issue, model=model, station="coast", leads=[
                dict(lead_minutes=h, wet_probability=.4) for h in (15, 30, 60)])
            (data / "coast.json").write_text(json.dumps(coast))
            (data / "grid.json").write_text("{")
            result = observe(data / "cache", data, data / "not-fitted.json")
            self.assertIn("error", result["grid"])
            self.assertEqual(result["auxiliary"]["status"], "collecting")
            self.assertIsNotNone(SourceStore(data/"cache").get_issue("coast-auxiliary-inputs-v1", issue))

    def test_missing_coast_exits_nonzero_and_archives_the_grid(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            cache = data / "cache"
            issue = int(time.time()) // 300 * 300
            grid = {
                "issue_time": issue,
                "leads": [{"minutes": h} for h in (0, 15, 30, 60)],
            }
            (data / "grid.json").write_text(json.dumps(grid))
            result = subprocess.run(
                [
                    sys.executable,
                    Path(__file__).with_name("record_live.py"),
                    "--root",
                    cache,
                    "--data",
                    data,
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(result.returncode, 1, result.stderr)
            report = json.loads(result.stdout)
            self.assertEqual(report["coast"]["error"], "FileNotFoundError")
            self.assertEqual(report["grid"], issue)
            store = SourceStore(cache)
            self.assertEqual(
                store.get_issue("production_grid", issue)["leads"], grid["leads"]
            )
            self.assertIsNone(store.get_issue("production_coast", issue))

    def test_bad_coast_leaves_grid_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            issue = int(time.time()) // 300 * 300
            (data / "coast.json").write_text("{}")
            (data / "grid.json").write_text(json.dumps(dict(issue_time=issue,
                leads=[dict(minutes=h) for h in (0, 15, 30, 60)])))
            result = observe(data / "cache", data, None)
            self.assertIn("error", result["coast"])
            self.assertEqual(result["grid"], issue)
