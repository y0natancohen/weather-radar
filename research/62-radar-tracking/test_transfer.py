import unittest
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

spec = spec_from_file_location(
    f"research.{Path(__file__).parent.name}.transfer",
    Path(__file__).with_name("transfer.py"),
)
t = module_from_spec(spec)
spec.loader.exec_module(t)


class TestWeatherTransfer(unittest.TestCase):
    def test_subset_requires_aligned_forecasts(self):
        predictions = {"grid": np.arange(5), "motion": np.arange(5) + 4}
        rows = t.subset(predictions, [2, 0])
        self.assertEqual(list(rows["grid"]), [2, 0])
        self.assertEqual(list(rows["motion"]), [6, 4])
        for broken in ({}, {**predictions, "bad": np.arange(4)}):
            with self.assertRaisesRegex(ValueError, "^Expected aligned forecast rows$"):
                t.subset(broken, [2, 0])

    def test_center_and_patch_share_geometry(self):
        x, y = np.asarray(t.live.pixel(*t.live.COAST)) - t.live.CENTER + 41
        masks = np.zeros((3, 82, 82))
        masks[:, y, x] = 1
        features = t.summaries((masks, masks * 6))
        np.testing.assert_array_equal(features[:, :2], [[1, 6]] * 3)
        np.testing.assert_allclose(features[:, 2], t.WEIGHTS[:, 12, 12])
        np.testing.assert_allclose(features[:, 3], 6 * features[:, 2])
        with self.assertRaises(ValueError):
            t.summaries((masks * np.nan, masks))

    def test_only_training_labels_enter_corrections(self):
        rng = np.random.default_rng(71)
        panel = rng.random((120, 23))
        tracks = rng.random((120, 3, 4))
        y = rng.integers(0, 5, len(panel))
        mask = np.arange(len(panel)) < 100

        def refit():
            return t.models(
                panel,
                {"combined": tracks, "tracker": tracks},
                2,
                y,
                np.ones(len(y)),
                mask,
            )

        q, params = refit()
        np.testing.assert_array_equal(q["tracker"], q["combined"])
        y[~mask] = -1
        self.assertEqual(refit()[1], params)
        y[0] = -1
        with self.assertRaisesRegex(ValueError, "^Expected complete training targets$"):
            refit()

    def test_storm_gap_and_missing_minute(self):
        mm = np.zeros(900)
        tips = [10, 100, 210, 700]
        mm[tips] = 1
        mm[200] = np.nan
        groups, _ = t.clusters(mm, np.array(tips), 10000)
        np.testing.assert_array_equal(groups, [1, 1, 2, 3])
        self.assertEqual(t.interval(groups, np.ones(4), np.zeros(4)), [0.0, 0.0])

    def test_alert_rule_and_incomplete_window(self):
        mm = np.zeros(1440)
        mm[115] = 0.2
        p = np.array([0.5, 0.25, 0.005])
        q = t.wet_distribution(p, 15)
        weights = np.array([2, 1, 1])
        predictions = {"grid": q, "tracker": q}

        def report():
            return t.summarize(
                np.array([100, 120, 140]),
                np.ones((3, 23)),
                mm,
                0,
                15,
                predictions,
                weights,
                {"tracker": 0.2},
                "grid",
            )

        result = report()
        self.assertEqual(result["tracker_minus"]["grid"]["interval"], [0, 0])
        scores = result["scores"]["tracker"]
        self.assertEqual(scores["alerts"]["half"]["tp"], 2)
        self.assertEqual(scores["alerts"]["earlier"]["fp"], 1)
        self.assertEqual(scores["calibration"][0][:2], [1, 0])
        self.assertAlmostEqual(scores["brier"], (0.5 + 0.25**2 + 0.005**2) / 4)
        mm[114] = np.nan
        with self.assertRaisesRegex(
            ValueError, "^Ineligible rows in paired evaluation$"
        ):
            report()

    def test_threshold_weights_do_not_change_probabilities(self):
        p = np.array([0.2, 0.3, 0.8])
        q = t.wet_distribution(p, 60)
        before = q.copy()
        locked = t.thresholds(
            {"tracker": q}, np.array([1, 0, 1]), np.array([1, 5, 1]), np.ones(3, bool)
        )
        self.assertAlmostEqual(locked["tracker"], 0.8)
        np.testing.assert_array_equal(before, q)

    def test_nearest_tip_across_gap_uses_date_even_if_farther_tip_is_reachable(self):
        mm = np.zeros(200)
        mm[[90, 130]] = 1
        mm[95] = np.nan
        groups, dates = t.clusters(mm, np.array([100, 120]), 1440)
        self.assertEqual(groups[0], -dates[0])
        self.assertEqual(groups[1], 2)
        mm[90] = 0
        groups, _ = t.clusters(mm, np.array([100]), 1440)
        self.assertEqual(groups[0], 1)

    def test_projection_files_round_trip_and_reject_mismatches(self):
        with TemporaryDirectory() as temp:
            output = Path(temp)
            args = SimpleNamespace(output=output, consensus=False)
            choice = {"flow": "lk", "variant": "spread"}
            stamps = [100, 105]
            cube = np.arange(24, dtype=float).reshape(2, 3, 4) / 24
            names = ("lk_pure", "lk_combined", "lk_spread", "lk_adaptive", "rank_pure")
            for i, name in enumerate(names):
                t.save_projection(output, name, stamps, cube / (i + 1), "matched")
            arrays, fingerprint = t.projected(args, choice, stamps)
            self.assertEqual(fingerprint, "matched")
            np.testing.assert_allclose(arrays["tracker"], np.sqrt(cube / 3))
            np.testing.assert_array_equal(arrays["tracker"], arrays["spread"])
            with self.assertRaises(AssertionError):
                t.projected(args, choice, stamps[::-1])
            t.save_projection(output, "lk_spread", stamps, cube, "different")
            with self.assertRaisesRegex(ValueError, "Unpaired tracker inputs"):
                t.projected(args, choice, stamps)
            np.savez(
                output / "lk_spread.npz",
                issue=stamps,
                projected=cube,
                inputs="matched",
                source="stale",
            )
            with self.assertRaisesRegex(ValueError, "Tracker changed"):
                t.projected(args, choice, stamps)

    def test_equal_probabilities_enter_together(self):
        curve = t.precision_recall(
            np.array([0.3, 0.3, 0.6]),
            np.array([True, False, False]),
            np.array([2, 1, 1]),
        )
        self.assertEqual(curve, [[0.6, 0.3], [0, 0.5], [0, 1]])

    def test_receipt_preserves_older_motion_as_issued(self):
        from unittest.mock import MagicMock, patch

        path = MagicMock()
        path.read_bytes.return_value = b"[[180000,10],[180300,15]]"
        source = MagicMock()
        source.__truediv__.return_value = path
        data = {
            "motion": {3000: [0.6, 0.7, 0.8], 3005: [0.2, 0.1, 0.4]},
            "n": 0,
            "stamps": np.array([3000]),
            "regional": np.zeros((1, 23)),
            "archive": {"minutes": [[60 * t, 0.1] for t in range(3013, 3023)]},
        }
        radar = {"tracker": t.wet_distribution(np.array([0.2]), 15)}
        with patch.object(t.experiment, "COAST", source):
            results, predicted = t.receipt(data, 15, radar, {})
        np.testing.assert_allclose(predicted["tracker"], [0.5, 0.2])
        np.testing.assert_allclose(predicted["motion"], [0.6, 0.2])
        self.assertEqual(results["receipt"]["n"], 2)
        self.assertEqual(results["strict"]["n"], 1)
