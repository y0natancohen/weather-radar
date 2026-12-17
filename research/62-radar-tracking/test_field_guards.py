"""Boundary cases for spatial scores and calibration."""

import unittest
from unittest.mock import patch

import fields
import numpy as np
from compare import paired, summarize, summarize_totals


class FieldGuardTests(unittest.TestCase):
    def test_sparse_storm_bootstrap_includes_the_partial_last_batch(self):
        truth = np.zeros((82, 82), np.uint8)
        truth[40, 40] = truth[20, 20] = 1
        dry = np.zeros_like(truth)
        hit = fields.score(truth, truth, truth)
        miss = fields.score(dry, dry, truth)
        # 21 storms put the last draw beyond the 100,000-index memory budget.
        candidate = np.stack([hit] * 10 + [miss] * 11)
        reference = np.stack([miss] * 21)
        result = paired(candidate, reference, np.arange(21))["csi"]
        draws = np.random.default_rng(62).integers(21, size=(5000, 21))
        expected = np.quantile((draws < 10).mean(axis=1), [0.025, 0.975])
        self.assertEqual(result["valid_events"], 21)
        self.assertAlmostEqual(result["equal_event_gain"], 10 / 21)
        np.testing.assert_allclose(result["ci95"], expected)

    def test_lattice_is_two_kilometers_before_pixel_rounding(self):
        with patch.object(fields, "radar_cell", wraps=fields.radar_cell) as project:
            rows, cols = fields._lattice()
        anchor, *points = [call.args for call in project.call_args_list]
        self.assertEqual(anchor, (32.08, 34.78))
        radians = np.deg2rad(np.array(points) - anchor)
        north, east = 6371 * radians.T
        expected = np.array([(x, y) for x in (-2, 0, 2) for y in (-2, 0, 2)])
        np.testing.assert_allclose(north, expected[:, 1], atol=1e-5)
        np.testing.assert_allclose(
            east * np.cos(np.deg2rad(anchor[0])), expected[:, 0], atol=1e-5
        )
        np.testing.assert_equal(rows, [37, 33, 30] * 3)
        np.testing.assert_equal(cols, np.repeat([30, 33, 36], 3))

    def test_halo_echo_contributes_to_windows_but_not_hits(self):
        truth = np.zeros((82, 82), np.uint8)
        mask = np.zeros_like(truth)
        truth[8, 8] = mask[8, 7] = 1
        ring = summarize(fields.score(mask, mask, truth)[None])["by_cut"]["1"]["ring"]
        self.assertEqual((ring["hits"], ring["false"], ring["missed"]), (0, 0, 1))
        # The boundary clips the two squares to k by k and k by k-1 centers.
        for width in (5, 9, 17):
            self.assertAlmostEqual(ring[f"fss{width}"], (width - 1) / width)

    def test_probabilities_and_observations_are_pooled_in_disjoint_zones(self):
        prob = np.full((82, 82), 0.22, np.float32)
        prob[33:49, 33:49] = 0.27
        truth = np.zeros_like(prob)
        truth[33:41, 33:49] = 16
        truth[8, 8] = 16
        rank = np.full_like(prob, 0.12)
        zones = summarize(fields.score(prob, rank, truth)[None])["by_cut"]["1"]
        for name, size, wet, p in (
            ("central", 256, 128, prob[33, 33]),
            ("ring", 4100, 1, prob[8, 8]),
        ):
            zone = zones[name]
            bucket = zone["reliability"][2]
            self.assertEqual(bucket["count"], size)
            self.assertEqual(bucket["mean_prob"], float(p))
            self.assertEqual(bucket["observed"], wet / size)
            self.assertAlmostEqual(zone["wet_brier"], (1 - float(p)) ** 2, places=12)
            self.assertAlmostEqual(zone["clear_brier"], float(p) ** 2, places=12)
            self.assertAlmostEqual(zone["rank_mae"], 16 - float(rank[8, 8]), places=12)

    def test_reject_rank_overflow_and_mismatched_fields_before_cropping(self):
        full = np.zeros((82, 82), np.float32)
        extra = np.zeros((83, 83), np.float32)
        for args in ((full, extra, extra), (full, full, extra), (extra, extra, extra)):
            with self.assertRaisesRegex(ValueError, "^expected matching 82×82 fields$"):
                fields.score(*args)
        with self.assertRaisesRegex(ValueError, "16"):
            fields.score(full, full + 17, full)

    def test_mixed_central_hits_misses_and_false_alarms(self):
        truth = np.zeros((82, 82), np.uint8)
        prob = np.zeros_like(truth, dtype=np.float32)
        truth[35, 35:40] = 6
        prob[35, 38:41] = 1
        stats = fields.score(prob, prob * 4, truth)
        result = summarize(stats[None])
        zone = result["by_cut"]["1"]["central"]
        expected = {
            "hits": 2,
            "false": 1,
            "missed": 3,
            "correct_clear": 250,
            "csi": 2 / 6,
            "precision": 2 / 3,
            "recall": 2 / 5,
            "f1": 4 / 8,
            "area_bias": 3 / 5,
            "rank_mae": 26 / 6,
        }
        self.assertEqual({k: zone[k] for k in expected}, expected)
        self.assertEqual(
            [b["lower"] for b in zone["reliability"]], [i / 10 for i in range(10)]
        )
        dry = np.zeros_like(truth)
        blank = fields.score(dry, dry, dry)
        self.assertEqual(summarize(blank[None])["lattice"]["correct_clear"], 9)
        with self.assertRaisesRegex(
            ValueError, "^paired fields disagree on observed echo counts$"
        ):
            paired(stats[None], blank[None], ["a"])
        for groups in ([], ["a", "b"]):
            with self.assertRaisesRegex(
                ValueError, "^require one common event id per pair of origins$"
            ):
                paired(stats[None], stats[None], groups)
        with np.errstate(invalid="raise", divide="raise"):
            pairs = paired(
                np.stack([blank, stats]), np.stack([blank, stats]), ["a", "b"]
            )
        self.assertEqual(
            (pairs["groups"], pairs["draws"], pairs["seed"]), (2, 5000, 62)
        )
        self.assertEqual(pairs["brier"]["valid_events"], 2)

    def test_pooling_preserves_small_dry_losses_from_float32_inputs(self):
        dry = np.zeros((82, 82), np.float32)
        # The second loss is smaller than a float32 rounding step at the first.
        rows = [fields.score(dry + p, dry, dry) for p in (0.5, 2**-14)]
        summary = summarize(np.asarray(rows, dtype=np.float32))
        self.assertAlmostEqual(summary["brier"], (0.25 + 2**-28) / 2, places=14)

    def test_summarize_requires_complete_finite_origins(self):
        for shape in ((fields.SIZE,), (1, fields.SIZE - 1), (0, fields.SIZE)):
            with self.assertRaisesRegex(
                ValueError, f"^expected nonempty, finite n×{fields.SIZE} statistics$"
            ):
                summarize(np.zeros(shape))
        for stats, n in (
            (np.zeros(fields.SIZE - 1), 1),
            (np.zeros(fields.SIZE), 0),
            (np.full(fields.SIZE, np.nan), 1),
        ):
            with self.assertRaisesRegex(
                ValueError,
                "^Expected finite pooled statistics and a positive origin count$",
            ):
                summarize_totals(stats, n)
