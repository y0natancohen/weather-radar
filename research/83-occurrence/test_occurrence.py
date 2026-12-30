import unittest
from hashlib import sha256
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
from diagnostics import decisions, episode_ids, fitted, loss, uncertainty
from occurrence_study import A, M, check_reader, conditional, timeline
from occurrence_data import rps


class OccurrenceTests(unittest.TestCase):
    def test_audit_uses_verified_frames_as_of_issue(self):
        from radar import checked_jobs

        frames = [b"a", b"b", b"c", b"d", b"e"]
        bank = dict(
            scan_time=np.arange(0, 1500, 300),
            scan_received=np.arange(0, 1500, 300) + 100,
            scan_start=np.arange(6),
            scan_png=np.frombuffer(b"".join(frames), np.uint8),
            scan_sha256=np.array([sha256(f).hexdigest().encode() for f in frames]),
            ages_seconds=np.array([1500, 1200, 900, 600]),
        )
        with patch("replay82.station_inputs", return_value=(np.zeros((1, 3)), None, None, None)):
            issues = np.array([1500])
            (issue, inputs, _, future, fresher), = checked_jobs(bank, issues)
            self.assertEqual(issue, 1500)
            self.assertEqual(inputs, frames[:4])
            self.assertEqual(future, [None, None, None])
            self.assertEqual(fresher, frames[4])
            bank["scan_received"][3] = 1501
            with self.assertRaisesRegex(ValueError, "Late release input"):
                list(checked_jobs(bank, issues))
            bank["scan_received"][3] = 1500
            bank["scan_sha256"][0] = bank["scan_sha256"][1]
            with self.assertRaisesRegex(ValueError, "Wrong scan bytes"):
                list(checked_jobs(bank, issues))

    def test_conditional_shares_and_null_probability(self):
        with self.assertRaises(ValueError):
            conditional(np.array([[1.0, 0, 0, 0, 0]]))
        levels = np.array([[0.0, 0.0, 0.5, 0.8]])
        shares = np.eye(4)[None, :, :]
        motion = np.full((1, 9), 0.4)
        p, bars = timeline(levels, shares, motion)
        np.testing.assert_allclose(p[:, A], levels)
        np.testing.assert_allclose(bars.sum(-1), 1.0)
        np.testing.assert_allclose(bars[0, 1], [0.8, 0.2 * 2 / 3, 0.2 / 3, 0, 0])
        np.testing.assert_allclose(bars[0, 6], [0.5, 0, 0, 0.5, 0])
        d = SimpleNamespace(issue=[0], e={"motion": motion}, cut=np.zeros(13))
        from predictor import POLICY

        d.cut[M] = [POLICY["coast"]["thresholds"][str(j * 5)] for j in M]
        check_reader(d, p, bars, shares)
        y = np.arange(13)[None, :] % 5
        self.assertAlmostEqual(loss(y, bars).mean(), rps(y, bars))

    def test_calls_count_replacements(self):
        y = np.array([3, 3, 4, 0, 0, 1])
        on = np.array([True, False, True, False, True, False])
        prior = np.array([False, True, False, True, False, False])
        row = decisions(y, y * 0, y == 4, on, prior, np.array([1, 1, 2, -1, -1, 3]))
        self.assertEqual((row["recovered"], row["lost"], row["new_events"], row["lost_events"]), (2, 1, 1, 0))
        self.assertEqual((row["added_fp"], row["removed_fp"], row["fp_change"]), (1, 1, 0))
        self.assertEqual(row["heavy_miss"], 1)

    def test_strict_eligibility_and_inclusive_cut(self):
        y = np.array([0, 1, 3])
        p = np.array([0.2, 0.4, 0.4])
        self.assertEqual(fitted(p, y), 0.4)
        self.assertEqual(fitted(p, y, 2), 0.4)
        with self.assertRaises(ValueError):
            fitted(np.array([0.0, np.nan, 0.5]), y)

    def test_gap_separates_episodes(self):
        gauge = np.zeros(50, int)
        gauge[[3, 10, 18, 40]] = 1
        gauge[14] = -1
        d = SimpleNamespace(gauge=gauge, target=60 * np.array([3, 10, 18, 40]), start=0, y=np.ones(4))
        np.testing.assert_array_equal(episode_ids(d), [1, 1, 2, 3])

    def test_cluster_resampling(self):
        result, omit = uncertainty(np.array([0.1, 0.1, -0.1]), np.array([1, 1, 2]), higher=True)
        self.assertAlmostEqual(result["delta"], 0.1 / 3)
        self.assertAlmostEqual(omit[1], -0.1)
        self.assertAlmostEqual(omit[2], 0.1)
        self.assertEqual(result["improved_groups"], 1)
