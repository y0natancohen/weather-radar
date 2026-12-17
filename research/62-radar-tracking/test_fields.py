"""Independent spatial and grouped verification checks."""

import json
import unittest

import numpy as np
from compare import paired, summarize
from fields import score


def field(value):
    return np.full((82, 82), value, dtype=np.float32)


class FieldTests(unittest.TestCase):
    def test_against_direct_full_windows_including_halo(self):
        rng = np.random.default_rng(62)
        truth = rng.integers(0, 17, (82, 82))
        rank = rng.uniform(0, 16, truth.shape)
        prob = rng.random(truth.shape)
        out = summarize(score(prob, rank, truth)[None])
        center = np.zeros((66, 66), dtype=bool)
        center[25:41, 25:41] = True
        for cut in (1, 5, 9):
            p = prob >= 0.5 if cut == 1 else rank >= cut
            o = truth >= cut
            for width in (1, 5, 9, 17):
                # A direct sliding window checks both the box filter and the chosen centers.
                start = 8 - width // 2
                pf, of = [
                    np.lib.stride_tricks.sliding_window_view(mask, (width, width))[
                        start : start + 66, start : start + 66
                    ].mean(axis=(2, 3))
                    for mask in (p, o)
                ]
                for name, zone in (("central", center), ("ring", ~center)):
                    num = ((pf - of) ** 2)[zone].sum()
                    den = (pf**2 + of**2)[zone].sum()
                    self.assertAlmostEqual(
                        out["by_cut"][str(cut)][name][f"fss{width}"], 1 - num / den
                    )
        self.assertAlmostEqual(
            out["fss"],
            0.6 * out["by_cut"]["1"]["central"]["fss9"]
            + 0.4 * out["by_cut"]["1"]["ring"]["fss9"],
        )

    def test_thresholds_bins_and_lattice_orientation(self):
        truth = field(9)
        rank = field(5)
        prob = field(0.5)
        prob[33:49, 33:49] = 0
        prob[38, 44] = 1
        out = summarize(score(prob, rank, truth)[None])
        self.assertEqual(out["core_csi"], 0)
        self.assertEqual(out["by_cut"]["5"]["weighted"]["csi"], 1)
        self.assertEqual(out["central_csi"], 1 / 256)
        self.assertEqual(out["csi"], 0.6 / 256 + 0.4)
        self.assertEqual(out["rank_mae"], 4)
        self.assertEqual(out["lattice_csi"], 1 / 9)
        self.assertEqual(out["lattice"]["points"]["grid_1_1"]["hits"], 1)
        self.assertEqual(out["brier"], 0.6 * 255 / 256 + 0.4 * 0.25)
        self.assertEqual(out["wet_brier"], out["brier"])
        self.assertIsNone(out["clear_brier"])
        self.assertEqual(out["by_cut"]["1"]["central"]["reliability"][9]["count"], 1)
        self.assertEqual(out["by_cut"]["1"]["ring"]["reliability"][5]["count"], 4100)
        self.assertEqual(out["by_cut"]["1"]["ring"]["reliability"][5]["observed"], 1)

    def test_pooled_ratios_and_union(self):
        full = score(field(1), field(12), field(10))
        truth = field(0)
        truth[40, 40] = 1
        truth[8, 8] = 1
        missed = score(field(0), field(0), truth)
        out = summarize(np.stack((full, missed)))
        self.assertAlmostEqual(out["csi"], 0.6 * 256 / 257 + 0.4 * 4100 / 4101)
        self.assertAlmostEqual(out["rank_mae"], 0.6 * 513 / 257 + 0.4 * 8201 / 4101)
        self.assertAlmostEqual(out["precision"], 1)
        self.assertEqual(out["recall"], out["csi"])
        self.assertEqual(out["f1"], out["fss1"])

    def test_all_clear_is_undefined_except_probability_loss(self):
        clear = field(0)
        stats = score(clear, clear, clear)[None]
        out = summarize(stats)
        self.assertEqual(out["brier"], 0)
        self.assertEqual(out["clear_brier"], 0)
        for metric in (
            "fss",
            "f1",
            "csi",
            "central_csi",
            "rank_mae",
            "core_csi",
            "wet_brier",
        ):
            self.assertIsNone(out[metric])
        self.assertEqual(out["by_cut"]["1"]["ring"]["correct_clear"], 4100)
        comparison = paired(stats, stats, ["day"])
        self.assertEqual(comparison["fss"]["valid_fraction"], 0)
        self.assertIsNone(comparison["fss"]["ci95"])
        self.assertIsNone(comparison["brier"]["leave_one_out"]["day"])
        json.dumps([out, comparison], allow_nan=False)

    def test_paired_draws_retain_whole_events_and_dry_days(self):
        clear = field(0)
        one = field(1)
        hit = score(one, one, one)
        miss = score(clear, clear, one)
        quiet = score(clear, clear, clear)
        candidate = np.stack([hit, hit, miss, quiet])
        baseline = np.stack([miss, miss, hit, quiet])
        groups = ["a", "a", "b", "c"]
        out = paired(candidate, baseline, groups)
        self.assertEqual(out, paired(candidate, baseline, groups))
        for key in ("fss", "csi", "brier"):
            direction = -1 if key == "brier" else 1
            expected = direction * (
                summarize(candidate)[key] - summarize(baseline)[key]
            )
            self.assertAlmostEqual(out[key]["gain"], expected)
            self.assertEqual(out[key]["equal_event_gain"], 0)
            self.assertEqual(out[key]["ci95"], [-1, 1])
        self.assertEqual(out["csi"]["leave_one_out"]["a"], -1)
        self.assertEqual(out["fss"]["leave_one_out"]["b"], 1)
        self.assertEqual(out["brier"]["leave_one_out"]["a"], -0.5)
        self.assertEqual(out["brier"]["valid_fraction"], 1)
        selections = np.random.default_rng(62).integers(3, size=(5000, 3))
        valid = (selections != 2).any(axis=1).mean()
        self.assertEqual(out["csi"]["valid_fraction"], valid)
        self.assertEqual(out["fss"]["valid_fraction"], valid)

    def test_reject_invalid_or_unpaired_inputs(self):
        clear = field(0)
        for invalid in (field(-1), field(1.01), field(np.nan), clear[8:-8, 8:-8]):
            with self.assertRaises(ValueError):
                score(invalid, clear, clear)
        with self.assertRaises(ValueError):
            score(clear, clear, field(17))
        stats = score(clear, clear, clear)[None]
        with self.assertRaises(ValueError):
            paired(stats, score(clear, clear, field(1))[None], ["a"])
        with self.assertRaises(ValueError):
            paired(stats, stats, [])
        with self.assertRaises(ValueError):
            summarize(stats[:0])
