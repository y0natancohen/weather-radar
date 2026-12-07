import unittest

from rain import forecast_row


class ForecastTest(unittest.TestCase):
    def test_changes_and_uncovered_minutes(self):
        payload = {"Summary": {"Phrase": "Rain approaching"}, "Summaries": [
            {"StartMinute": 0, "EndMinute": 9, "Type": "No Precipitation"},
            {"StartMinute": 10, "EndMinute": 15, "Type": "Rain"},
        ]}
        self.assertIn("now=dry | +10m=Rain | +15m=Rain | +30m=unknown", forecast_row(payload))
