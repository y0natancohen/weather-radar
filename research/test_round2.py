"""Synthetic checks for the registered forecast study."""
import tempfile
import unittest
from pathlib import Path

from round2_runner import INCUMBENT, STARTS, exclusive, file_hashes, schedule, score_origin


class RunnerTests(unittest.TestCase):
    def test_schedule_matches_registered_cases(self):
        self.assertEqual(len(schedule(STARTS[0], 1)), 670)
        blind = schedule(STARTS[2], 3)
        self.assertEqual(len(blind), 223)
        self.assertEqual(str(blind[0]), "2026-02-16 03:00:00")
        self.assertEqual(str(blind[-1]), "2026-03-15 21:00:00")

    def test_missing_origin_is_paired(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = schedule(STARTS[0], 1)[0]
            _, reason, totals = score_origin((t, [INCUMBENT, "lk:1:0.4"], Path(tmp)))
            self.assertEqual(reason, "missing")
            self.assertIsNone(totals)
            hashes = file_hashes(Path(tmp), [t])
            self.assertEqual(len(hashes), 9)
            self.assertTrue(all(h is None for h in hashes.values()))

    def test_exclusive_freeze(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "frozen.json"
            exclusive(p, {"finalist": "a"})
            with self.assertRaises(FileExistsError):
                exclusive(p, {"finalist": "b"})
            self.assertIn('"a"', p.read_text())

    def test_all_arms_and_leads_share_actual_labels(self):
        import numpy as np
        from PIL import Image
        from models import CENTER
        from prepare import stamps

        with tempfile.TemporaryDirectory() as tmp:
            t = schedule(STARTS[0], 1)[0]
            for stamp in stamps(t):
                image = Image.new("P", (940, 940))
                image.putpalette([0, 0, 0, 1, 101, 239] + [0] * 762)
                x, y = CENTER
                image.paste(1, (x - 4, y - 4, x + 4, y + 4))
                image.save(Path(tmp) / stamp.strftime("%Y%m%d%H%M.png"), transparency=0)
            _, reason, totals = score_origin((t, [INCUMBENT, "lk:1:0.4"], Path(tmp)))
            self.assertIsNone(reason)
            self.assertEqual(totals.shape, (2, 5, 3, 5))
            np.testing.assert_array_equal(totals[0, :, :, 2], totals[1, :, :, 2])
            self.assertTrue((totals[:, :, 0, 2] == 64).all())
            self.assertTrue((totals[:, :, 0, 4] == 256).all())
