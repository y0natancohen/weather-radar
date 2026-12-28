from __future__ import annotations

import unittest

import numpy as np
import regional72 as r


class RegionalReplay(unittest.TestCase):
    def test_centered_windows_and_missing_readings(self):
        mm = np.zeros(65)
        mm[[0, 4, 5, 19, 60, 64]] = [0.1, 0.1, 0.3, 0.7, 0.2, 0.7]
        mm[12] = np.nan
        y, groups = r.outcomes(mm, 1000, np.array([1002]))
        self.assertEqual(y.tolist(), [[2, 3, -1, 4, 0, 0, 0, 0, 0, 0, 0, 0, 4]])
        self.assertNotEqual(groups[0, 0], groups[0, 3])

    def test_matching_target_assignments(self):
        mm = np.zeros(90)
        mm[19], mm[39] = 0.1, 0.4
        y, groups = r.outcomes(mm, 1000, np.array([1002, 1007]))
        for a in (y, groups):
            np.testing.assert_array_equal(a[0, 1:], a[1, :-1])

    def test_unavailable_range_fails(self):
        with self.assertRaisesRegex(ValueError, "span"):
            r.outcomes(np.zeros(70), 1000, np.array([1010]))

    def test_clear_frames_match_serving(self):
        frame = (np.zeros((328, 328), np.uint8), np.zeros((328, 328), np.float32))
        future, base = r.regional.predict_with_base([frame] * 4, None)
        _, early, late = r.regional.transition_design([frame] * 4, None)
        tracks = np.zeros((1, 3, 3, 4))
        # The dual-flow network gives nonzero coverage even for blank frames.
        for j, features in ((0, early), (2, late)):
            tracks[0, j, 2, ::2] = features[31, 31, -2:]
        panel = {
            "x": np.zeros((1, 23)),
            "tracks": tracks,
            "current": np.array([[base[h][0][31, 31] for h in r.t.LEADS]]),
        }
        now, shares = r.nowcast.predict(*np.zeros((5, 1)))
        p, mass = r.anchors(panel, now)
        np.testing.assert_allclose(mass[0, 0, 1:], now * shares[0])
        for j, h in enumerate(r.t.LEADS, 1):
            wet = future[h][0][31, 31]
            np.testing.assert_allclose(p[0, j], wet, rtol=0, atol=1e-12)
            np.testing.assert_allclose(mass[0, j, 1:], wet * future[h][1][31, 31])

    def test_changed_panel_fails(self):
        with self.assertRaisesRegex(ValueError, "Unexpected data version"):
            r.verify(r.R / "rain_target.py", r.PANEL)


if __name__ == "__main__":
    unittest.main()
