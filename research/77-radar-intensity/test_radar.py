from datetime import datetime, timezone
import json
from pathlib import Path
import unittest

import numpy as np

import radar_fit as radar
import replay_radar as replay


class RadarTests(unittest.TestCase):
    def test_projected_and_current_rank_only(self):
        x = np.arange(47, dtype=float)[None, :]
        np.testing.assert_array_equal(radar.signals(x), [[[4, 1], [7, 1], [10, 1]]])
        for invalid in [np.nan, -1, np.inf]:
            x[0, 7] = invalid
            with self.assertRaises(ValueError):
                radar.signals(x)

    def test_fixed_at_training_center_and_stronger_echo_increases_each_tail(self):
        shares = np.array([[.5, .3, .15, .05]] * 3)
        x = np.zeros((3, 3, 2))
        x[:, :, 0] = np.arange(3)[:, None]
        params = dict(center=np.ones((3, 2)), slopes=[.3, 0])
        p = radar.predict(shares, x, params)
        np.testing.assert_allclose(p[1], shares)
        np.testing.assert_allclose(p.sum(-1), 1)
        self.assertTrue((np.diff(p.cumsum(2)[:, :, :3], axis=0) < 0).all())

    def test_negative_association_cannot_invert_rank(self):
        x = np.tile([[1, 0], [0, 0]], (3, 1))
        h = np.repeat(np.arange(3), 2)
        fit = radar.fit(x, h, np.tile([0, 3], 3), np.ones(6), np.full((3, 4), .25), (0,))
        self.assertEqual(fit["slopes"], [0, 0])

    def test_training_and_coefficients(self):
        issue, lead, weights, x, labels = radar.training(radar.projections())
        np.testing.assert_array_equal(np.bincount(lead), [519, 494, 469])
        self.assertLess((issue.max() + 62) * 60, datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp())
        stored = json.loads(Path(__file__).with_name("results.json").read_bytes())
        full = replay.base.fits()["complete"]
        for target, y in labels.items():
            prior = np.array([full[h][target] for h in radar.FUTURE])
            for view, cols in [("projected", (0,)), ("now", (1,)), ("both", (0, 1))]:
                actual = radar.fit(x, lead, y, weights, prior, cols)
                expected = stored["parameters"][target + "_" + view]
                for field in ("center", "slopes"):
                    np.testing.assert_allclose(actual[field], expected[field], atol=1e-9, rtol=0)

    def test_only_near_lead_changes(self):
        fixed = np.full((2, 4, 5), .2)
        adjusted = fixed.copy()
        adjusted[:, :, 1:] = [.1, .15, .25, .3]
        near = replay.taper(fixed, adjusted, [1, 0, 0])
        np.testing.assert_array_equal(near[:, [0, 2, 3]], fixed[:, [0, 2, 3]])
        np.testing.assert_allclose(near[:, 1], adjusted[:, 1])
        decay = replay.taper(fixed, adjusted, [1, .5, .25])
        np.testing.assert_array_equal(decay[:, :, 0], fixed[:, :, 0])
        np.testing.assert_allclose(decay[:, 3], .75 * fixed[:, 3] + .25 * adjusted[:, 3])

    def test_minute_bursts_require_dry_break_and_one_or_two_heavy_minutes(self):
        ticks = np.array([[0, 1, 2, 0, 0], [1, 2, 1, 1, 1], [0, 1, 1, 0, 0],
                          [2, 0, 2, 0, 0], [2, 2, 2, 0, 0]])
        np.testing.assert_array_equal(replay.bursts(ticks), [True, False, False, True, False])

    def test_changed_panel_rejected_before_scoring(self):
        with self.assertRaisesRegex(ValueError, "Unexpected Coast"):
            replay.run(Path(__file__), None, None)
