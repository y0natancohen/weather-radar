import gzip
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from freeze_rate import observations
from promote import prepare
import rps_score as scoring
from score import checksum

DRY = [1, 0, 0, 0, 0]
LIGHT = [0, 1, 0, 0, 0]
HEAVY = [0, 0, 0, 1, 0]


class UnifiedReviewTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.base = self.root / "benchmark.json"
        self.submission = self.root / "candidate.json"
        self.archive = self.root / "cutoff.json.gz"
        self.incumbent = dict(scoring.CONTRACT, model="quarter82_spatial", issues=[
            [0, [LIGHT] * 4], [300, [DRY] * 4],
        ])
        self.base.write_text(json.dumps(dict(
            incumbent=self.incumbent, labels=[[3] * 4, [0] * 4],
            previous=[[-1, 0, 0, 0], [3] * 4],
        )))
        self.enterContext(patch("rps_score.REFERENCE_SHA256", checksum(self.base)))

    def submit(self, now, **changes):
        data = dict(self.incumbent, model="test", issues=[
            [0, [now, LIGHT, LIGHT, LIGHT]], [300, [DRY] * 4],
        ])
        self.submission.write_text(json.dumps({**data, **changes}))

    def cutoff(self, **changes):
        archive = dict(
            model="test", benchmark_sha256=checksum(self.submission),
            target_id=scoring.RATE_TARGET, leads=list(scoring.LEADS),
            issues=[[4200, [0.42] * 4], [4500, [0.2] * 4]],
            minutes=[[t * 60, 0.1 if t in (68, 83, 98, 128) else 0] for t in range(68, 138)],
            holdout_start=None,
        )
        self.archive.write_bytes(gzip.compress(json.dumps({**archive, **changes}).encode()))

    def test_now_breaks_binary_tie_and_fits_all_four_thresholds_after_selection(self):
        self.submit(HEAVY)
        self.cutoff()
        result = prepare(self.root, self.archive, self.submission)
        self.assertEqual(result["status"], "pending_approval")
        self.assertEqual(result["incumbent"]["rps"], 0.25)
        self.assertEqual(result["candidate"]["rps"], 0.1875)
        self.assertEqual(result["candidate"]["brier"]["rain"], 0)
        self.assertEqual(result["incumbent"]["brier"]["rain"], 0)
        self.assertEqual(result["candidate"]["future_rain_brier"], 0)
        self.assertEqual(set(result["decisions"]["leads"]), {"0", "15", "30", "60"})
        for row in result["decisions"]["leads"].values():
            self.assertEqual(row["release_threshold"], 0.42)
            self.assertEqual(row["refit"]["f1"], 1)

    def test_rps_alone_can_win_even_if_rain_brier_worsens(self):
        self.submit([0.1, 0, 0, 0.9, 0])
        result = scoring.compare(self.root, self.submission)
        self.assertEqual(result["verdict"], "REVIEW")
        self.assertGreater(result["candidate"]["brier"]["rain"], 0)
        self.assertEqual(result["candidate"]["future_rain_brier"], 0)
        self.assertAlmostEqual(sum(result["candidate"]["brier"].values()) / 4,
                               result["candidate"]["rps"])

    def test_incumbent_id_is_reserved_for_exact_self_comparison(self):
        self.submit(LIGHT, model=self.incumbent["model"])
        self.assertEqual(scoring.compare(self.root, self.submission)["verdict"], "HOLD")
        self.submit(HEAVY, model=self.incumbent["model"])
        with self.assertRaisesRegex(ValueError, "distinct model ID"):
            scoring.compare(self.root, self.submission)

    def test_loss_and_tie_skip_archive(self):
        for now in (DRY, LIGHT):
            self.submit(now)
            result = prepare(self.root, self.archive, self.submission)
            self.assertEqual(result["status"], "rejected")
            self.assertNotIn("decisions", result)

    def test_reliability_and_transitions_use_only_valid_previous_labels(self):
        self.submit(HEAVY)
        leads = scoring.compare(self.root, self.submission)["candidate"]["by_lead"]
        self.assertEqual(leads["0"]["missing_prior"], 1)
        self.assertEqual(leads["0"]["onset_at_half"]["tp"], 0)
        self.assertEqual(leads["15"]["onset_at_half"]["tp"], 1)
        self.assertEqual(leads["15"]["cessation_at_half"]["tp"], 1)
        self.assertEqual(leads["0"]["reliability"]["heavy_plus"][-1],
                         dict(decile=9, n=1, forecast=1, observed=1))
        labels = np.array([1, 0])
        mass = np.array([[.5, .5, 0, 0, 0]] * 2)
        result = scoring.lead_report(labels, np.array([0, 1]), mass)
        self.assertEqual(result["rain_at_half"]["fp"], 1)
        self.assertEqual(result["cessation_at_half"]["fn"], 1)

    def test_reject_wrong_contract_order_coverage_or_probabilities(self):
        for changes in (dict(metric_id="binary"), dict(target_id="total"), dict(version="v2"),
                        dict(classes=list(reversed(scoring.RATE_CLASSES))), dict(model=""),
                        dict(leads=[15, 30, 60]), dict(issues=self.incumbent["issues"][::-1]),
                        dict(issues=self.incumbent["issues"][:1]),
                        dict(issues=[self.incumbent["issues"][0]] * 2)):
            self.submit(HEAVY, **changes)
            with self.assertRaises(ValueError):
                scoring.compare(self.root, self.submission)
        for dist in ([True, 0, 0, 0, 0], [1, 0], [0] * 5, [float("nan")] * 5, [-1, 2, 0, 0, 0]):
            self.submit(dist)
            with self.assertRaises(ValueError):
                scoring.compare(self.root, self.submission)
        self.submission.write_text('{"issues": [], "issues": []}')
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            scoring.compare(self.root, self.submission)
        self.base.write_text("{}")
        with self.assertRaisesRegex(ValueError, "changed"):
            scoring.compare(self.root)

    def test_reject_archive_mismatch_or_overlap(self):
        self.submit(HEAVY)
        for changes in (dict(model="other"), dict(benchmark_sha256="wrong"),
                        dict(target_id="rain_sum_m2_p2_v1"), dict(leads=[15, 30, 60]),
                        dict(issues=[[3900, [0.5] * 4]])):
            self.cutoff(**changes)
            with self.assertRaises(ValueError):
                prepare(self.root, self.archive, self.submission)

    def test_freeze_requires_complete_consistent_readings(self):
        ticks = np.zeros((2, 65), dtype=int)
        ticks[0, 0:3] = [2, 3, 0]
        labels, previous = observations([0, 300], ticks)
        self.assertEqual(labels[0], [3, 0, 0, 0])
        self.assertEqual(previous[0][0], -1)
        self.assertEqual(previous[1][0], 3)
        with self.assertRaises(ValueError):
            observations([0, 300], ticks[:, :-1])
        ticks[1, 0] = 1
        with self.assertRaises(ValueError):
            observations([0, 300], ticks)
