import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from publish import project, publish


class PublisherTests(unittest.TestCase):
    def setUp(self):
        self.issue = int(time.time()) // 300 * 300
        self.raw = {"station": "coast", "issue_time": self.issue, "private": "ignored",
                    "leads": [{"lead_minutes": lead, "wet_probability": 0.2,
                               "request": {"private": "ignored"}} for lead in (15, 30, 60)]}

    def test_cell_distributions_must_cover_the_grid_and_sum_to_one(self):
        raw = dict(version=1, issue_time=self.issue, scan_time=self.issue-600,
                   grid=dict(width=1, height=1, x0=0, y0=0, image_size=1, west=0, east=1, south=0, north=1),
                   leads=[dict(minutes=h, target_time=self.issue+60*h, wet_probability=[[.8]],
                               wet_shares=[.1,.2,.3,.4]) for h in (0,15,30,60)])
        now = raw["leads"][0]
        now["wet_shares"] = [[[0,0,.5,.5]]]
        self.assertEqual(project("grid", raw)["leads"][0]["wet_shares"], now["wet_shares"])
        for invalid in [[], [[]], [[[0,0,0,0]]], [[[0,0,-1,2]]], [[[0,0,.5,.5],[0,0,.5,.5]]]]:
            now["wet_shares"] = invalid
            with self.assertRaises(ValueError):
                project("grid", raw)

    def test_only_known_model_ids_are_public(self):
        self.raw["model"] = "coast_phase51_full_strength"
        self.assertEqual(project("coast", self.raw)["model"], self.raw["model"])
        self.raw["model"] = "private"
        self.assertNotIn("model", project("coast", self.raw))

    def test_motion_requires_matching_lead_ids(self):
        self.raw["model"] = "coast_motion_25_v1"
        for row in self.raw["leads"]:
            row["model"] = self.raw["model"]
        self.assertEqual(project("coast", self.raw)["model"], self.raw["model"])
        self.raw["leads"][1]["model"] = "coast_phase51_full_strength"
        with self.assertRaisesRegex(ValueError, "Mixed"):
            project("coast", self.raw)

    def test_projection_drops_private_model_inputs(self):
        result = project("coast", self.raw)
        self.assertEqual(set(result), {"issue_time", "leads"})
        for row in result["leads"]:
            self.assertEqual(set(row), {"lead_minutes", "wet_probability"})

    def test_failed_publication_retries_and_acknowledged_issue_is_deduplicated(self):
        with tempfile.TemporaryDirectory() as tmp, patch("publish.build_opener") as opener:
            directory = Path(tmp)
            source = directory / "coast.json"
            source.write_text(json.dumps(self.raw))
            send = opener.return_value.open
            send.side_effect = TimeoutError
            args = ("coast", directory, directory, "https://example.org", "test-key")
            with self.assertRaises(TimeoutError):
                publish(*args)
            self.assertFalse((directory / "coast.receipt").exists())
            send.side_effect = None
            send.return_value.__enter__.return_value.status = 204
            publish(*args)
            publish(*args)
            self.raw["issue_time"] -= 300
            source.write_text(json.dumps(self.raw))
            publish(*args)
            self.assertEqual(send.call_count, 2)


if __name__ == "__main__":
    unittest.main()
