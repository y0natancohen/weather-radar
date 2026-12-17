import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from publish import build, project, publish
from test_predictor import inputs


class PublisherTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.grid, self.coast = inputs()
        self.grid["private"] = "sensitive"
        self.grid["grid"]["private"] = "sensitive"
        self.grid["leads"][0]["request"] = "sensitive"
        self.coast["input_health"] = "sensitive"
        self.save("grid", self.grid)
        self.save("coast", self.coast)

    def save(self, name, value):
        (self.root / (name + ".json")).write_text(json.dumps(value))

    def test_only_fused_fields_leave_device(self):
        result = project(build(self.root, 1850))
        self.assertEqual(
            set(result), {"model", "issue_time", "scan_time", "coast_cell", "grid", "leads"}
        )
        self.assertNotIn("sensitive", json.dumps(result))
        self.assertEqual(result["leads"][1]["wet_probability"][1][1], 0.9)
        self.assertEqual(result["coast_cell"], [1, 1])

    def test_bad_challenger_cannot_overwrite_complete_issue(self):
        first = build(self.root, 1850)
        grid, coast = inputs(2100)
        self.save("grid", grid)
        coast["leads"][1]["model"] = "other"
        self.save("coast", coast)
        with self.assertRaises(ValueError):
            build(self.root, 2140)
        self.assertEqual(json.loads((self.root / "champion.json").read_bytes()), first)

    def test_late_station_cannot_revise_an_issued_forecast(self):
        self.save("coast", inputs(1500)[1])
        self.assertIsNone(build(self.root, 1919))
        first = build(self.root, 1920)
        self.assertIsNone(first["coast_cell"])
        self.save("coast", self.coast)
        self.assertEqual(first, build(self.root, 1960))
        self.save("grid", inputs(1500)[0])
        self.assertEqual(first, build(self.root, 1990))

    def test_missing_station_and_expired_issue(self):
        (self.root / "coast.json").unlink()
        self.assertIsNone(build(self.root, 1840))
        self.assertIsNone(build(self.root, 2100))
        self.assertFalse((self.root / "champion.json").exists())

    def test_failed_publication_retries_and_acknowledged_issue_is_deduplicated(self):
        with patch("publish.build_opener") as opener:
            send = opener.return_value.open
            send.side_effect = TimeoutError
            args = (build(self.root, 1840), self.root, "https://example.org", "test-key")
            with self.assertRaises(TimeoutError):
                publish(*args)
            self.assertFalse((self.root / "champion.receipt").exists())
            send.side_effect = None
            send.return_value.__enter__.return_value.status = 204
            publish(*args)
            publish(*args)
            self.assertEqual(send.call_count, 2)
            self.assertEqual(send.call_args[0][0].full_url, "https://example.org/publish/champion")
            other = dict(args[0], coast_cell=None)
            with self.assertRaises(ValueError):
                publish(other, *args[1:])
