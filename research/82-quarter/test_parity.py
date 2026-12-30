import unittest

import numpy as np

from compare82 import ANCHORS, parity


class ReplayTest(unittest.TestCase):
    def setUp(self):
        p = np.full((2, 13, 5), 0.2)
        self.panel = {"mass": p.copy(), "issue": np.array([10, 20])}
        self.actual = {
            "issues": np.array([10, 20]),
            "v7": p.copy(),
            "candidate": p.copy(),
            "rates": np.full((2, 2, 4), 0.25),
        }
        self.expected = p[:, ANCHORS]

    def check(self):
        return parity(self.panel, self.actual, self.expected)

    def test_rejects_realignment(self):
        self.check()
        self.actual["issues"] = self.actual["issues"][::-1]
        with self.assertRaises(AssertionError):
            self.check()

    def test_rejects_shifted_intensity_at_each_lead(self):
        for j in range(13):
            with self.subTest(lead=j * 5):
                row = self.actual["candidate"][0, j]
                row[1:3] = [0.1, 0.3]
                with self.assertRaises(AssertionError):
                    self.check()
                row[1:3] = 0.2

    def test_preserves_occurrence_even_inside_numeric_tolerance(self):
        self.actual["candidate"][1, 8, 0] += 1e-10
        with self.assertRaises(AssertionError):
            self.check()

    def test_rejects_wrong_private_input(self):
        self.actual["rates"][0, 1, 1:3] = [0.1, 0.4]
        with self.assertRaises(AssertionError):
            self.check()
