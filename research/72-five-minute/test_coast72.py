from __future__ import annotations

import base64
import hashlib
import unittest

import numpy as np
from coast72 import frames_as_of, outcomes


class CoastTest(unittest.TestCase):
    def test_centered_disjoint_targets_and_missing_minutes(self):
        t = 1800000000
        y, group = outcomes(
            np.array([t]),
            [
                (t + k * 60, 0.1 if k in (2, 3, 7) else 0.0)
                for k in range(-2, 63)
                if k != 12
            ],
        )
        np.testing.assert_array_equal(y[0], [1, 2, -1] + [0] * 10)
        self.assertGreater(group[0], 0)

    def test_conflicting_rows_and_issue_order(self):
        t = 1800000000
        for values in ([(t, 0.1), (t, 0.2)], [(t, np.nan)], [(t, -0.1)]):
            with self.assertRaises(ValueError):
                outcomes(np.array([t]), values)
        for issue in ([t + 1], [t, t], [t + 300, t]):
            with self.assertRaises(ValueError):
                outcomes(np.array(issue), [])

    def test_scans_stop_at_issue_time(self):
        t = 1800000000
        raw = b"snapshot"
        digest = hashlib.sha256(raw).hexdigest()
        images = {digest: base64.b64encode(raw)}
        radar = {
            t - age * 60: [(t - 1, "earlier"), (t, digest), (t + 1, "later")]
            for age in (25, 20, 15, 10)
        }
        self.assertEqual(frames_as_of(t, radar, images), [raw] * 4)
        with self.assertRaisesRegex(ValueError, "checksum"):
            frames_as_of(t, radar, {digest: base64.b64encode(b"incorrect")})
        radar[t - 600] = [(t + 1, digest)]
        with self.assertRaisesRegex(ValueError, "on-time"):
            frames_as_of(t, radar, images)
