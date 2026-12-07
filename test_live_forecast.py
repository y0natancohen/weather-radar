import io
import unittest
from datetime import datetime
from unittest.mock import patch

from PIL import Image

import rain


class LiveForecastTest(unittest.TestCase):
    def test_delayed_scan_predicts_same_target_for_both_models(self):
        scan = datetime(2026, 12, 7, 10, 10, tzinfo=rain.LOCAL)
        frames = [{"forecast_time": f"2026-12-07 10:{minute}:00", "file_name": minute}
                  for minute in ("00", "05", "10")]
        im = Image.new("P", (940, 940))
        im.putpalette([0, 0, 0, 0, 190, 180])
        out = io.BytesIO()
        im.save(out, format="PNG", transparency=0)
        with patch.object(rain, "radar_bytes", return_value=out.getvalue()), patch.object(
            rain.time, "time", return_value=scan.timestamp()+11*60
        ):
            result = rain.forecast_home(frames, scan, 32.08, 34.78)
            self.assertIn("10:35 IST | primary=no echo | previous=no echo | scan lead=25 min", result)
            with self.assertRaisesRegex(ValueError, "missing consecutive"):
                rain.forecast_home(frames[1:], scan, 32.08, 34.78)
