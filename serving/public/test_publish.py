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
