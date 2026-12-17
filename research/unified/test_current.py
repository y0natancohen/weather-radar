from __future__ import annotations

import unittest

import current


class CurrentTest(unittest.TestCase):
    def test_frozen_reference_and_unmodified_decision(self):
        report = current.compare()
        self.assertEqual(report["test"], 791)
        self.assertEqual(report["wet"], 56)
        baseline = report["models"]["smoothed"]
        self.assertAlmostEqual(baseline["brier"], .028682289797, places=11)
        self.assertEqual(baseline["tp"], 47)
        self.assertEqual(baseline["fp"], 29)
        self.assertFalse(baseline["strict_win"])
