import json
import tempfile
import time
import unittest
from pathlib import Path

from record_live import observe
from source_store import SourceStore


class CaptureTest(unittest.TestCase):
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
