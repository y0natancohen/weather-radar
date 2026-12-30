"""Independent checks of the regional and Coast replay reports."""

import gzip
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from datetime import UTC, datetime
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from test_transfer import t


def probabilities(wet):
    p = np.asarray(wet)
    return np.column_stack([1 - p, p, np.zeros((len(p), 3))])


class TransferMetrics(unittest.TestCase):
    def test_design_separates_issue_and_target_inputs(self):
        panel = np.square(np.arange(1, 25, dtype=float))[None]
        now = [1, 4, 9]
        for j, expected in enumerate(
            [
                [1, 4, 25, 36, *now],
                [1, 7, 64, 81, *now, 13, 14],
                [1, 10, 121, 144, *now, 13, 14, 21, 484, 529],
            ]
        ):
            coverage, refit = t.design(panel, j)
            np.testing.assert_array_equal(coverage, [expected[:2]])
            np.testing.assert_array_equal(refit, [expected])

    def test_models_apply_the_selected_lead_to_all_rows_after_fitting(self):
        panel = np.zeros((3, 23))
        tracks = np.zeros((3, 3, 4))
        tracks[:, 1, -1] = np.log([1, 2, 4])

        def fit(matrix, labels, weights):
            np.testing.assert_array_equal(weights, [3, 1])
            np.testing.assert_array_equal(labels, np.eye(5)[[2, 4]])
            beta = np.zeros((matrix.shape[1], 5))
            beta[-1, 0] = 1
            return beta

        with patch.object(t.replay, "fit", side_effect=fit):
            predictions, coefficients = t.models(
                panel,
                {"tracker": tracks},
                1,
                np.array([2, -1, 4]),
                np.array([3, 7, 1]),
                np.array([True, False, True]),
            )
        self.assertEqual(set(predictions), {"coverage", "refit", "tracker"})
        self.assertEqual(set(coefficients), set(predictions))
        for name, width in (("coverage", 2), ("refit", 9), ("tracker", 13)):
            self.assertEqual(np.shape(coefficients[name]), (width, 5))
            np.testing.assert_allclose(predictions[name].sum(axis=1), 1)
        np.testing.assert_allclose(predictions["tracker"][:, 0], [1 / 5, 2 / 6, 4 / 8])

    def test_utc_dates_nearest_tip_ties_and_six_hour_boundary(self):
        mm = np.zeros(3000)
        mm[[400, 760, 1200]] = 0.1
        groups, dates = t.clusters(mm, np.array([39, 40, 980, 981, 1560, 1561]), 1440)
        np.testing.assert_array_equal(dates, [1, 1, 1, 1, 2, 2])
        np.testing.assert_array_equal(groups, [-1, 1, 1, 2, 2, -2])
        mm[500] = np.nan
        np.testing.assert_array_equal(
            t.clusters(mm, np.array([400, 760]), 1440)[0], [1, 2]
        )
        np.testing.assert_array_equal(
            t.clusters(np.zeros(1500), np.array([0, 1440]), 1440)[0], [-1, -2]
        )
        mm[1121] = 0.1
        np.testing.assert_array_equal(
            t.clusters(mm, np.array([760, 1121]), 1440)[0], [2, 3]
        )
        # A CI worker on UTC would otherwise conceal use of its local time zone.
        with patch.object(t, "datetime", wraps=datetime) as clock:
            self.assertEqual(t.utc(1500), "1970-01-02T01:00:00Z")
            clock.fromtimestamp.assert_called_once_with(90000, UTC)

    def test_paired_interval_uses_whole_clusters_with_sampling_weights(self):
        groups = np.array([1, 1, 2, 2])
        weights = np.array([1, 3, 1, 4])
        delta = np.array([0.75, -0.25, -0.5, 0.5])
        np.testing.assert_allclose(t.interval(groups, weights, delta), [0, 0.3])

    def test_bootstrap_replays_the_registered_seed_and_draw_count(self):
        # Two groups alone often produce the same quantiles for any seed.
        groups = np.tile(np.arange(30), 2)
        mass = np.arange(1, 61)
        losses = np.sin(mass)
        chosen = np.random.default_rng(62).choice(30, size=(5000, 30))
        rows = np.concatenate([chosen, chosen + 30], axis=1)
        draws = np.average(losses[rows], axis=1, weights=mass[rows])
        np.testing.assert_allclose(
            t.interval(groups, mass, losses),
            np.percentile(draws, [2.5, 97.5]),
            rtol=0,
            atol=1e-14,
        )

    def test_threshold_and_curve_eligibility(self):
        wet = np.array([0, 1, -1])
        w = np.array([1, 3, 2])
        p = np.array([0.25, 0.75, 1.0])
        q = {"tracker": probabilities(p)}
        self.assertEqual(t.thresholds(q, wet, w, wet >= 0), {"tracker": 0.75})
        with self.assertRaisesRegex(
            ValueError, "^Cannot fit cutoffs on incomplete outcomes$"
        ):
            t.thresholds(q, wet, w, np.ones(3, bool))
        with self.assertRaises(ValueError):
            t.alerts(wet, w[:1], p[:2])
        self.assertEqual(
            t.precision_recall(p, wet == 2, w),
            [[1.0, 0.75, 0.25], [0.0, 0.0, 0.0], [None] * 3],
        )

    def test_weighted_summary_distinguishes_rain_transitions_and_quiet_days(self):
        issue = np.array([100, 180, 250, 1600, 3040, 3500, 4260])
        mm = np.zeros(3 * 1440)
        mm[[180, 250]] = 0.1
        mm[[113, 195, 3057, 3515]] = [0.2, 0.7, 0.1, 0.3]
        labels = np.array([2, 4, 0, 0, 1, 3, 0])
        weights = np.array([2, 1, 2, 3, 1, 2, 1])
        p = np.array([1, 0, 0.25, 0.5, 0.75, 0.125, 0.0625])
        panel = np.zeros((7, 23))
        panel[3, 13] = 1
        panel[6, 14] = 1
        tracker = probabilities(p)
        perfect = np.eye(5)[labels]
        report = t.summarize(
            1440 + issue,
            panel,
            mm,
            1440,
            15,
            {"tracker": tracker, "grid": perfect, "refit": tracker},
            weights,
            {"tracker": 0.75},
            "grid",
        )
        self.assertEqual(report["classes"], [3, 1, 1, 1, 1])
        self.assertEqual(
            [
                report[k]
                for k in ("dates", "dry_dates", "storms", "clusters", "n", "weighted")
            ],
            [3, 1, 3, 5, 7, 12],
        )
        s = report["scores"]["tracker"]
        losses = (p - (labels > 0)) ** 2
        self.assertAlmostEqual(s["brier"], weights @ losses / 12)
        # Forecast mass is entirely in classes 0 and 1. A threshold above
        # class 1 can err only when the observed class exceeds it.
        expected_cumulative = [s["brier"], 5 / 12, 3 / 12, 1 / 12]
        np.testing.assert_allclose(s["cumulative"], expected_cumulative)
        self.assertAlmostEqual(s["rps"], sum(expected_cumulative) / 4)
        np.testing.assert_allclose(
            s["by_class"],
            [
                s["brier"],
                weights @ (p - (labels == 1)) ** 2 / 12,
                2 / 12,
                2 / 12,
                1 / 12,
            ],
        )
        expected_groups = {
            "wet": [0, 1, 4, 5],
            "dry": [2, 3, 6],
            "onset": [0, 4, 5],
            "continuing": [1],
            "cessation": [2],
            "dry_break": [3],
            "dry_days": [3],
        }

        def stats(rows):
            mass = weights[rows]
            return [
                len(rows),
                sum(labels[rows] > 0),
                mass @ p[rows] / mass.sum(),
                mass @ (labels[rows] > 0) / mass.sum(),
                mass @ losses[rows] / mass.sum(),
            ]

        self.assertEqual(set(s["groups"]), set(expected_groups))
        for name, rows in expected_groups.items():
            np.testing.assert_allclose(s["groups"][name], stats(rows))
        np.testing.assert_allclose(
            s["calibration"],
            [stats(rows) for rows in ([1], [6], [5], [2], [3], [0, 4])],
        )
        np.testing.assert_allclose(s["low_during_rain"], stats([1]))
        half = s["alerts"]["half"]
        self.assertEqual([half[k] for k in ("tp", "fp", "fn", "tn")], [3, 3, 3, 3])
        self.assertEqual(half["false_per_dry_day"], 1)
        self.assertEqual(s["alerts"]["earlier"]["false_per_dry_day"], 0)
        self.assertNotIn("earlier", report["scores"]["grid"]["alerts"])
        self.assertEqual(
            [row[0] for row in s["precision_recall"]],
            [0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
        )
        served = json.loads((t.ROOT / "serving/thresholds.json").read_text())
        self.assertEqual(
            s["alerts"]["served"]["threshold"], served["grid"]["thresholds"]["15"]
        )
        self.assertEqual(s["precision_recall"][6], [0.5, 0.5, 0.5])
        self.assertEqual(s["curve"][0], [1, 0.75, 0.5, 0.25, 0.125, 0.0625, 0])
        change = report["tracker_minus"]["grid"]
        self.assertEqual(change, report["contrasts"]["refit_minus_grid"])
        self.assertAlmostEqual(change["mean"], s["brier"])
        np.testing.assert_allclose(
            change["wet_storm"], [[2, 1 / 3], [1, 0.25**2], [1, 0.875**2]]
        )
        self.assertEqual(report["tracker_minus"]["tracker"]["interval"], [0, 0])

    def test_false_alert_rate_uses_only_complete_utc_days(self):
        mm = np.zeros(3 * 1440)
        mm[1440] = 0.1
        issues = 7 * 1440 + np.array([30, 1440, 2 * 1440 + 30])

        def report(gauge):
            return t.summarize(
                issues,
                np.zeros((3, 23)),
                gauge,
                7 * 1440,
                15,
                {"tracker": probabilities([0.75, 0.125, 0])},
                np.ones(3, int),
                {},
                "grid",
            )

        complete = report(mm)
        self.assertEqual(complete["dry_dates"], 2)
        tracker = complete["scores"]["tracker"]
        self.assertEqual(tracker["alerts"]["half"]["false_per_dry_day"], 0.5)
        self.assertIsNone(tracker["low_during_rain"])
        self.assertEqual(report(mm[:-1])["dry_dates"], 1)

    def test_coast_contrasts_use_each_named_reference_and_signed_loss(self):
        mm = np.zeros(500)
        mm[260] = 0.1
        names = (
            "tracker",
            "motion",
            "refit",
            "pure",
            "combined",
            "rank",
            "adaptive",
            "spread",
            "consensus",
        )
        errors = {name: i / 16 for i, name in enumerate(names, 1)}
        forecasts = {k: probabilities([e, 1 - e]) for k, e in errors.items()}
        report = t.summarize(
            np.array([100, 200]),
            np.zeros((2, 23)),
            mm,
            0,
            60,
            forecasts,
            np.array([2, 1]),
            {},
            "coast",
        )
        expected = {
            "refit_minus_motion",
            "rank_minus_pure",
            "combined_minus_pure",
            "adaptive_minus_combined",
            "spread_minus_combined",
            "consensus_minus_combined",
        }
        self.assertEqual(set(report["contrasts"]), expected)
        for name, delta in report["contrasts"].items():
            model, base = name.split("_minus_")
            change = errors[model] ** 2 - errors[base] ** 2
            self.assertEqual(delta["mean"], change)
            self.assertEqual(delta["wet_storm"], [[1, change]])
            self.assertEqual(delta["interval"], [change, change])

    def test_bad_distributions_and_weights_stop_scoring(self):
        def run(q, w=1):
            t.summarize(
                np.array([100]),
                np.zeros((1, 23)),
                np.zeros(200),
                0,
                30,
                {"tracker": np.array([q])},
                np.array([w]),
                {},
                "grid",
            )

        for row in (
            [1, 0],
            [1.1, -0.1, 0, 0, 0],
            [1.01, 0, 0, 0, 0],
            [np.nan, 1, 0, 0, 0],
        ):
            with self.assertRaisesRegex(ValueError, "^Invalid distributions$"):
                run(row)
        run([1 - 1.5e-7, 0, 0, 0, 0])
        with self.assertRaises(AssertionError):
            run([0.8, 0, 0, 0, 0])
        with self.assertRaisesRegex(
            ValueError, "^Ineligible rows in paired evaluation$"
        ):
            run([1, 0, 0, 0, 0], 0)
        with self.assertRaisesRegex(
            ValueError, "^Ineligible rows in paired evaluation$"
        ):
            t.summarize(
                np.array([], int),
                np.empty((0, 23)),
                np.zeros(200),
                0,
                30,
                {},
                np.array([], int),
                {},
                "grid",
            )


class TransferPanels(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def test_cli_requires_every_input_before_processing(self):
        paths = ("data", "evidence", "input", "output", "panel")
        for omitted in paths:
            argv = [
                "transfer.py",
                *(f"--{p}={self.root}" for p in paths if p != omitted),
            ]
            with (
                patch("sys.argv", argv),
                redirect_stderr(StringIO()) as err,
                self.assertRaises(SystemExit) as code,
            ):
                t.main()
            self.assertEqual(code.exception.code, 2)
            self.assertIn(f"--{omitted}", err.getvalue())
        with (
            patch("sys.argv", ["transfer.py", "--help"]),
            redirect_stdout(StringIO()) as out,
            self.assertRaises(SystemExit) as code,
        ):
            t.main()
        self.assertEqual(code.exception.code, 0)
        self.assertIn("Offline paired rain replay", out.getvalue())

    def test_paired_keys_require_nonempty_methods_for_all_three_leads(self):
        row = {"tracker": 0.2, "motion": 0.7}
        for rows in ([], [row] * 2, [row] * 4, [{}] * 3, [row, {"tracker": 0.2}, row]):
            with self.assertRaisesRegex(ValueError, "^Unpaired forecast methods$"):
                t.paired_keys(rows)
        self.assertEqual(
            list(t.paired_keys([row, dict(reversed(row.items())), row])),
            ["tracker", "motion"],
        )

    def test_coast_mixes_each_benchmark_and_fresh_row_once(self):
        # The input stores regional rows first. Coast fitting must reorder the
        # matching projections and exclude the entire receipt panel from fitting.
        stamps = np.array([3500, 4000, 4200, 1000, 1200, 2000, 2300])
        panel = np.zeros((3, 23))
        panel[:, 0] = [35, 40, 42]
        coast = np.zeros((4, 23))
        coast[:, 0] = [10, 12, 20, 23]
        mm = np.zeros(4500)
        start = 75
        mm[np.array([1030, 2030, 4030]) - start] = 0.1
        self.enterContext(patch.object(t.experiment, "COAST", self.root))
        (self.root / "availability.json").write_text(
            json.dumps([[4000 * 60, 10], [4100 * 60, 15], [4200 * 60, 10]])
        )
        benchmark = SimpleNamespace(verified=lambda name: self.root / name)
        with gzip.open(self.root / "incumbent.csv.gz", "wt") as stream:
            stream.write(
                "issue_utc,lead_min,p_rain\n1970-01-02T09:20:00Z,30,0.6\n1970-01-02T14:20:00Z,30,0.1\n"
            )

        def row(issue, label, p):
            return SimpleNamespace(
                lead=30,
                issue=issue * 60,
                label=label,
                probabilities={"coast": p, "grid": 0.4},
                phase43=probabilities([0.5])[0],
            )

        data = {
            "regional": panel,
            "coast": coast,
            "n": 1,
            "stamps": stamps,
            "motion": {4100: [0, 0.3, 0], 4200: [0, 0.5, 0], 4000: [0, 0.9, 0]},
            "train": np.array([True, True, False, False]),
            "test": np.array([False, False, True, True]),
            "mm": mm,
            "start": start,
            "scorer": SimpleNamespace(benchmark=benchmark),
            "rows": [row(2300, 0, 0.2), row(2000, 1, 0.8), SimpleNamespace(lead=60)],
            "archive": {
                "minutes": [[60 * k, mm[k - start]] for k in range(4028, 4233)]
            },
        }
        tracker = probabilities([0, 0, 0.4, 0.6, 0.1, 0.9])
        tracks = {"tracker": stamps[:, None]}
        with patch.object(
            t, "models", return_value=({"tracker": tracker}, {"tracker": "fit"})
        ) as fit:
            report, params, (times, submission), later = t.coast_report(data, tracks, 1)
        x, maps, j, y, w, mask = fit.call_args.args
        np.testing.assert_array_equal(x[:, 0], [10, 12, 20, 23, 40, 42])
        np.testing.assert_array_equal(maps["tracker"][:, 0], 100 * x[:, 0])
        self.assertEqual(j, 1)
        np.testing.assert_array_equal(y, [1, 0, 1, 0, 1, 0])
        np.testing.assert_array_equal(w, np.ones(6))
        self.assertEqual(mask.dtype, np.dtype(bool))
        np.testing.assert_array_equal(mask, [True, True, False, False, False, False])
        self.assertEqual(params, {"tracker": "fit"})
        np.testing.assert_array_equal(times, [2000, 2300])
        np.testing.assert_allclose(submission, [0.7, 0.3])
        np.testing.assert_allclose(later["tracker"], [0.7, 0.3, 0.6])
        np.testing.assert_allclose(later["motion"], [0.9, 0.3, 0.5])
        for name, loss in {
            "motion": 0.04,
            "tracker": 0.09,
            "phase43": 0.25,
            "phase51": 0.085,
            "grid": 0.26,
        }.items():
            self.assertAlmostEqual(report["benchmark"]["scores"][name]["brier"], loss)
        self.assertAlmostEqual(report["receipt"]["scores"]["tracker"]["brier"], 0.18)
        self.assertAlmostEqual(report["strict"]["scores"]["tracker"]["brier"], 0.225)
        self.assertAlmostEqual(
            report["strict"]["scores"]["tracker"]["alerts"]["earlier"]["threshold"], 0.7
        )
        data["rows"][0].label = 1
        with (
            patch.object(t, "models", return_value=({"tracker": tracker}, {})),
            self.assertRaises(AssertionError),
        ):
            t.coast_report(data, tracks, 1)

    def test_review_archive_binds_prediction_rows_to_submission(self):
        import binary_replay

        submitted = [
            ([100, 200], [0.8, 0.2]),
            ([100, 200], [0.7, 0.3]),
            ([100, 200], [0.6, 0.4]),
        ]
        later = [{"motion": [0.5, 0.5], "tracker": values} for _, values in submitted]
        archive = {
            "model": "motion",
            "leads": [15, 30, 60],
            "target_id": t.TARGET,
            "holdout_start": None,
            "benchmark_sha256": "prior",
            "minutes": [
                [60 * i, 0.1 if i in (15, 30, 60) else 0] for i in range(13, 263)
            ],
        }
        scorer = SimpleNamespace(
            benchmark=SimpleNamespace(directory=self.root),
            result=Mock(return_value=(0.1, "better")),
        )
        data = {"motion": {200: [], 0: []}, "archive": archive, "scorer": scorer}
        with patch.object(
            binary_replay, "prepare", return_value={"status": "pending_approval"}
        ) as review:
            summary = t.decisions_report(data, submitted, later, self.root)
        path = self.root / "coast.csv"
        compressed = self.root / "coast.json.gz"
        scorer.result.assert_called_once_with(path)
        review.assert_called_once_with(self.root, compressed, path)
        self.assertEqual(compressed.read_bytes()[4:8], bytes(4))
        rows = t.read_values(path, "p_rain")
        self.assertEqual(len(rows), 6)
        self.assertEqual(rows["1970-01-01T01:40:00Z", 30], 0.7)
        self.assertEqual(rows["1970-01-01T03:20:00Z", 60], 0.4)
        recorded = json.loads(gzip.decompress(compressed.read_bytes()))
        self.assertEqual(
            recorded["issues"], [[0, [0.8, 0.7, 0.6]], [12000, [0.2, 0.3, 0.4]]]
        )
        self.assertEqual(recorded["benchmark_sha256"], t.checksum(path))
        self.assertEqual(recorded["model"], "offline_62_tracker")
        self.assertEqual(archive["benchmark_sha256"], "prior")
        self.assertEqual(summary["brier"], 0.1)
        self.assertEqual(summary["verdict_against_phase51"], "better")
        self.assertEqual(summary["diagnostic_pipeline"], "pending_approval")
        self.assertEqual(summary["decisions"]["motion"]["model"], "motion")
        leads = summary["decisions"]["tracker"]["leads"]
        self.assertEqual(
            [leads[str(h)]["release_threshold"] for h in t.LEADS], [0.8, 0.7, 0.6]
        )
        archive["metadata"] = float("nan")
        with (
            patch.object(binary_replay, "prepare") as prepare,
            self.assertRaisesRegex(ValueError, "Out of range float"),
        ):
            t.decisions_report(data, submitted, later, self.root)
        prepare.assert_not_called()

    def test_decision_export_requires_matching_keys_at_every_horizon(self):
        data = {
            "motion": {1000: [], 1200: []},
            "archive": {},
            "scorer": SimpleNamespace(result=lambda path: (0.1, "better")),
        }
        row = ([100, 200], [0.25, 0.75])
        for submitted in ([row, row], [row, row, ([100, 200], [0.25])]):
            with (
                self.subTest(submitted=submitted),
                self.assertRaisesRegex(ValueError, "zip"),
            ):
                t.decisions_report(data, submitted, [], self.root)
        with self.assertRaisesRegex(ValueError, "zip"):
            t.decisions_report(data, [row] * 3, [{"motion": [0.2]}] * 3, self.root)

    def test_decisions_reject_later_only_methods_and_stale_tracker_archives(self):
        import decisions
        import binary_replay

        scorer = SimpleNamespace(
            benchmark=SimpleNamespace(directory=self.root),
            result=lambda path: (0.1, "better"),
        )
        data = {
            "motion": {0: []},
            "archive": {"benchmark_sha256": "old"},
            "scorer": scorer,
        }
        row = ([0], [0.2])
        stale = self.root / "coast.json.gz"
        stale.write_bytes(b"previous run")
        motion = {"motion": [0.2]}
        for later, message in (
            (
                [motion, {**motion, "tracker": [0.1]}, motion],
                "^Unpaired forecast methods$",
            ),
            ([motion] * 3, "^Missing tracker forecast$"),
        ):
            with (
                self.subTest(message=message),
                patch.object(decisions, "evaluate", return_value={}),
                patch.object(
                    binary_replay, "prepare", return_value={"status": "pending"}
                ) as prepare,
            ):
                with self.assertRaisesRegex(ValueError, message):
                    t.decisions_report(data, [row] * 3, later, self.root)
                prepare.assert_not_called()
                self.assertEqual(stale.read_bytes(), b"previous run")

    def test_regional_split_excludes_receipts_from_cutoff_selection(self):
        jan, july = [t.replay.midnight(month) for month in (1, 7)]
        stamps = np.array(
            [jan - 150, jan + 60, jan + 160, july + 60, july + 160, july + 260]
        )
        start = jan - 300
        mm = np.zeros(july + 500 - start)
        mm[stamps[[0, 1, 3, 5]] + 60 - start] = 0.1
        panel = np.zeros((6, 23))
        panel[:, 9] = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
        ref = np.arange(4)[:, None]
        data = {
            "regional": panel,
            "stamps": stamps,
            "start": start,
            "mm": mm,
            "n": 4,
            "weights": np.array([1, 1, 1, 2, 1, 1]),
            "refs": {60: ref},
            "prior_tracks": np.zeros((6, 3, 4)),
        }
        # Uniform five-class logits give p(wet) = .8. The pooled test
        # includes one historical wet row with twice the sampling weight.
        prior = {
            "choice": "nearby",
            "coefficients": np.zeros((14, 5)).tolist(),
            "pooled": {
                "served": {"brier": 0.25},
                "nearby": {"brier": 0.19},
                "phase61": {"brier": 0.25},
            },
        }
        grid = ({"mean": [0], "scale": [1], "beta": [0, 0]}, [0.25] * 4)
        predictions = {
            "tracker": probabilities([0.1, 0.75, 0.25, 0.5, 0.25, 0.625]),
            "refit": probabilities([0.5] * 6),
        }
        self.enterContext(
            patch.object(t.replay, "horizon_models", return_value={60: grid})
        )
        predict = self.enterContext(
            patch.object(t.replay, "predict", wraps=t.replay.predict)
        )
        base = self.enterContext(
            patch.object(t.replay, "base_probs", return_value=probabilities([0.875]))
        )
        models = self.enterContext(
            patch.object(t, "models", return_value=(predictions, {}))
        )

        def replay_prior():
            (self.root / "tracking.json").write_text(
                json.dumps({"target_id": t.TARGET, "leads": {"60": prior}})
            )
            return t.regional_report(
                data, {"tracker": np.arange(8)}, SimpleNamespace(evidence=self.root), 2
            )[0]

        results = replay_prior()
        np.testing.assert_array_equal(
            models.call_args.args[5], [True, False, False, False, False, False]
        )
        np.testing.assert_array_equal(models.call_args.args[1]["tracker"], np.arange(6))
        self.assertIs(models.call_args.args[0], panel)
        self.assertEqual(models.call_args.args[2], 2)
        np.testing.assert_array_equal(models.call_args.args[3], [1, 1, 0, 1, 0, 1])
        np.testing.assert_array_equal(models.call_args.args[4], data["weights"])
        self.assertEqual(results["receipt"]["classes"], [1, 1, 0, 0, 0])
        self.assertEqual(
            [call.args[1] for call in predict.call_args_list], panel[:, 9].tolist()
        )
        np.testing.assert_array_equal(base.call_args.args[0], [[3]])
        self.assertEqual(base.call_args.args[1], 60)
        self.assertEqual(
            [results[k]["weighted"] for k in ("historical", "receipt", "pooled")],
            [2, 2, 4],
        )
        self.assertNotIn("phase43", results["pooled"]["scores"])
        self.assertAlmostEqual(
            results["historical"]["scores"]["phase43"]["brier"], 0.125**2
        )
        score = results["pooled"]["scores"]["tracker"]
        self.assertAlmostEqual(score["brier"], (0.5 + 0.25**2 + 0.375**2) / 4)
        self.assertEqual(score["alerts"]["earlier"]["threshold"], 0.75)
        self.assertEqual(score["in_sample_cutoff"]["threshold"], 0.5)
        self.assertEqual(score["in_sample_cutoff"]["tp"], 4)
        self.assertEqual(score["in_sample_cutoff"]["fp"], 0)

        prior["choice"] = "unknown"
        with self.assertRaisesRegex(ValueError, "^Unexpected Phase 61 fit$"):
            replay_prior()
        prior.update(choice="phase61", coefficients=np.zeros((12, 5)).tolist())
        predictions["refit"] = probabilities([0.8] * 6)
        prior["pooled"]["phase61"]["brier"] = 0.19 + 5e-8
        pooled = replay_prior()["pooled"]["scores"]
        self.assertAlmostEqual(pooled["proposal"]["brier"], 0.19)
        prior["pooled"]["phase61"]["brier"] = 0.2
        with self.assertRaises(AssertionError):
            replay_prior()

    def test_projection_fingerprint_binds_image_bytes_order_and_issue(self):
        path = self.root / "image.png"
        path.write_bytes(b"image A")
        reference = t.fingerprint([(100, [b"image A", b"image B"])])
        self.assertEqual(t.fingerprint([(100, [path, b"image B"])]), reference)
        self.assertNotEqual(t.fingerprint([(100, [b"image B", path])]), reference)
        self.assertNotEqual(t.fingerprint([(105, [path, b"image B"])]), reference)
        path.write_bytes(b"image C")
        self.assertNotEqual(t.fingerprint([(100, [path, b"image B"])]), reference)

    def test_misaligned_forecasts_rejected_before_subsetting(self):
        with self.assertRaisesRegex(ValueError, "aligned"):
            t.subset({"grid": np.ones(4), "tracker": np.ones(3)}, slice(2))

    def test_evaluation_exports_equal_lead_means_curves_fits_and_provenance(self):
        args = SimpleNamespace(
            data=self.root,
            input=self.root,
            evidence=self.root,
            output=self.root,
            panel=self.root / "coast.npz",
            consensus=True,
        )
        for name in ("coast.npz", "panel.npz", "tracks.npz", "tracking.json"):
            (self.root / name).write_text(name)
        jobs = [(105, [b"sample"])]
        key = t.fingerprint(jobs)
        variants = (
            "lk_pure",
            "lk_combined",
            "lk_adaptive",
            "lk_spread",
            "rank_pure",
            "consensus_pure",
        )
        for number, name in enumerate(variants, 1):
            t.save_projection(
                self.root, name, [105], np.full((1, 3, 4), (number / 8) ** 2), key
            )
        data = {"scorer": SimpleNamespace(incumbent=0.25), "stamps": [105]}

        def score(value):
            return {"brier": value, "rps": value / 2, "curve": [value, 1]}

        def regional(panel, projections, files, j):
            self.assertIs(panel, data)
            self.assertIs(files, args)
            scores = {"tracker": score(projections["tracker"][0, j, 0])}
            panels = {"pooled": {"scores": scores}}
            fit = [j]
            if j == 2:
                if extra == "panel":
                    panels["receipt"] = {"scores": {"tracker": score(0.3)}}
                if extra == "method":
                    scores["refit"] = score(0.1)
                if extra == "curve":
                    scores["tracker"]["curve"][0] = float("nan")
                if extra == "coefficient":
                    fit[0] = float("inf")
                if extra == "score":
                    scores["tracker"]["rps"] = float("nan")
            return panels, fit

        def coast(panel, projections, j):
            self.assertIs(panel, data)
            np.testing.assert_allclose(projections["consensus"], 0.75)
            phase51 = 5e-13 if extra == "near_zero" else 0.25
            scores = {"phase51": score(phase51), "tracker": score((j + 1) / 16)}
            return {"benchmark": {"scores": scores}}, [j + 10], j, j + 10

        stream = StringIO()
        extra = None
        with (
            patch.object(t, "schedule", return_value=jobs) as schedule,
            patch.object(t, "inputs", return_value=data) as inputs,
            patch.object(t, "regional_report", regional),
            patch.object(t, "coast_report", coast),
            patch.object(
                t, "decisions_report", return_value={"brier": 0.125}
            ) as review,
            redirect_stdout(stream),
        ):
            extra = "near_zero"
            data["scorer"].incumbent = 0.0
            with redirect_stdout(StringIO()):
                t.evaluate(args)
            extra = None
            data["scorer"].incumbent = 0.25
            schedule.reset_mock()
            inputs.reset_mock()
            review.reset_mock()
            t.evaluate(args)
            schedule.assert_called_once_with(args.data, args.evidence, args.input)
            inputs.assert_called_once_with(args)
            review.assert_called_once_with(data, [0, 1, 2], [10, 11, 12], self.root)
            review.return_value = {"brier": 0.15}
            with self.assertRaises(AssertionError):
                t.evaluate(args)
            review.return_value = {"brier": 0.125}
            review.reset_mock()
            for extra in ("panel", "method"):
                with (
                    self.subTest(extra=extra),
                    self.assertRaisesRegex(ValueError, "^Unpaired forecast methods$"),
                ):
                    t.evaluate(args)
            review.assert_not_called()
            for extra in ("curve", "coefficient", "score"):
                with (
                    self.subTest(extra=extra),
                    self.assertRaisesRegex(ValueError, "Out of range float"),
                ):
                    t.evaluate(args)
            extra = None
            jobs[0] = (105, [b"revised"])
            with self.assertRaisesRegex(
                ValueError, "^Source images changed since extraction$"
            ):
                t.evaluate(args)
        report = json.loads((self.root / "transfer.json").read_text())
        self.assertEqual(report["target_id"], t.TARGET)
        self.assertEqual(report["images"], key)
        self.assertEqual(report["panel"], t.checksum(args.panel))
        self.assertEqual(report["benchmark"], t.CONTENT_SHA256)
        self.assertEqual(report["code"], t.checksum(Path(t.__file__)))
        self.assertEqual(report["selection"], t.checksum(t.HERE / "freeze.json"))
        self.assertEqual(report["transport"], t.checksum(t.HERE / "transport.py"))
        self.assertEqual(
            report["phase61"],
            {
                k: t.checksum(self.root / k)
                for k in ("panel.npz", "tracks.npz", "tracking.json")
            },
        )
        self.assertEqual(
            report["features"],
            {name: t.checksum(self.root / (name + ".npz")) for name in variants},
        )
        self.assertEqual(json.loads(stream.getvalue()), report["means"])
        self.assertEqual(
            stream.getvalue(), json.dumps(report["means"], indent=2) + "\n"
        )
        self.assertEqual(
            report["means"]["regional_pooled"]["tracker"],
            {"brier": 1 / 3, "rps": 1 / 6},
        )
        self.assertEqual(
            report["means"]["coast_benchmark"]["tracker"], {"brier": 0.125, "rps": 0.0625}
        )
        self.assertEqual(
            report["regional"]["60"]["pooled"]["scores"]["tracker"],
            {"brier": 0.5, "rps": 0.25},
        )
        curves = self.root / "curves.json.gz"
        fits = self.root / "coefficients.json"
        self.assertEqual(curves.read_bytes()[4:8], bytes(4))
        self.assertEqual(report["curves"], t.checksum(curves))
        self.assertEqual(report["fits"], t.checksum(fits))
        self.assertEqual(
            json.loads(gzip.decompress(curves.read_bytes()))["coast_benchmark_30"][
                "tracker"
            ],
            [0.125, 1],
        )
        self.assertEqual(
            json.loads(fits.read_text())["60"], {"regional": [2], "coast": [12]}
        )
