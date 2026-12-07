import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from PIL import Image

from evaluate import HALF_INPUT, evaluate, predictions, velocity


class ReplayTests(unittest.TestCase):
    def test_known_motion_without_wraparound(self):
        old = np.zeros((2 * HALF_INPUT, 2 * HALF_INPUT), np.uint8)
        old[160:171, 159:165] = 1
        current = np.roll(old, (2, 3), axis=(0, 1))
        self.assertEqual(velocity(old, current), (3, 2))
        gx, gy = np.meshgrid(np.arange(132, 196), np.arange(132, 196))
        for step, (_, shifted, _, _) in enumerate(
            predictions(old, old, current, gx, gy), 1
        ):
            truth = np.roll(current, (2 * step, 3 * step), axis=(0, 1))
            np.testing.assert_array_equal(shifted, truth[gy, gx])

    def test_dry_week_with_missing_target(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            start = datetime(2026, 11, 1, 12)
            end = start + timedelta(minutes=70)
            for i in range(15):
                if i == 8:
                    continue
                im = Image.new("P", (940, 940))
                im.putpalette([0, 0, 0, 0, 190, 120])
                im.save(
                    folder
                    / (start + timedelta(minutes=i * 5)).strftime("%Y%m%d%H%M.png"),
                    transparency=0,
                )
            result = evaluate(
                folder, {"latitude": 32.08, "longitude": 34.78}, start, end
            )
            self.assertEqual(result["valid"], 14)
            self.assertEqual(result["scores"]["translation"][12]["cases"], 1)
            self.assertEqual(result["complete_dry_start_windows"], 0)
