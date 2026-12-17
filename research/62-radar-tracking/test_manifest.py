import unittest

from inventory import minute
from splits import events, split


class EligibilityTests(unittest.TestCase):
    def test_local_clock(self):
        self.assertIsNone(minute("202603270210"))
        self.assertIsNone(minute("202610250110"))
        self.assertIsNone(minute("202601021202"))
        self.assertEqual(minute("202601021205") - minute("202601021200"), 5)

    def test_silence_is_not_dry(self):
        slots = {0: {"active": True}, 1000: {"active": True}}
        self.assertEqual(events(slots), {0: 1000})
        slots.update({i * 5: {"active": False} for i in range(1, 72)})
        self.assertEqual(events(slots), {0: 1000})
        slots[360] = {"active": False}
        self.assertEqual(events(slots), {0: 0, 1000: 1000})

    def test_crossing_event_and_incomplete_targets(self):
        start = minute("202603010000")
        data = {
            str(t): {"t": start + t, "active": t in (-80, 10)}
            for t in range(-120, 121, 5)
            if t != 45
        }
        splits, counts = split(data)
        self.assertNotIn("15", splits["confirmation"])
        self.assertGreater(counts["selection"]["purged"], 0)
        data["-80"]["active"] = False
        splits, counts = split(data)
        self.assertIn("15", splits["confirmation"])
        self.assertNotIn("50", splits["confirmation"])
        self.assertGreater(
            counts["confirmation"]["targets"][0], counts["confirmation"]["continuous"]
        )


class InventoryTests(unittest.TestCase):
    def test_only_identical_decoded_revisions_are_interchangeable(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        import archive
        import numpy as np

        with TemporaryDirectory() as root:
            for i in range(2):
                folder = Path(root, str(i))
                folder.mkdir()
                (folder / "202603010000.png").write_bytes(
                    b"\x89PNG\r\n\x1a\n" + bytes([i])
                )
            with patch.object(archive, "supported", return_value=np.array([1])):
                self.assertEqual(list(dict(archive.inventory(root))), ["202603010000"])
            with (
                patch.object(
                    archive, "supported", side_effect=[np.array([1]), np.array([2])]
                ),
                self.assertRaisesRegex(ValueError, "Conflicting scans"),
            ):
                dict(archive.inventory(root))
