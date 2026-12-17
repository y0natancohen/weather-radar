import json
import unittest
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from unittest.mock import patch

import numpy as np

# Research imports the radar decoder from the repository's own evaluate.py.
spec = spec_from_file_location(
    "regional_evaluation", Path(__file__).with_name("evaluate.py")
)
evaluation = module_from_spec(spec)
spec.loader.exec_module(evaluation)
t = evaluation.t


class RegionalEvaluation(unittest.TestCase):
    def test_release_rows_preserve_july_embargo_but_never_fit_on_missing_truth(self):
        january, july = map(t.replay.midnight, (1, 7))
        for h in evaluation.METHODS:
            stamps = np.array(
                [
                    january - h - 3,
                    january - h - 2,
                    january + 24,
                    january + 25,
                    july - h - 3,
                    july - h - 2,
                    july + 24,
                    july + 25,
                    july + 30,
                    july + 35,
                ]
            )
            y = np.array([0, 0, 0, 1, 1, 1, 0, 0, -1, 2])
            train, validation, test, eligible, split = evaluation.cohorts(
                stamps, h, y, 9
            )
            np.testing.assert_array_equal(np.flatnonzero(train), [0])
            np.testing.assert_array_equal(np.flatnonzero(validation), [3, 4])
            np.testing.assert_array_equal(np.flatnonzero(test), [7, 9])
            np.testing.assert_array_equal(np.flatnonzero(eligible), [3, 4, 5, 6, 7, 9])
            self.assertEqual(
                split[eligible].tolist(),
                ["validation", "validation", "gap", "gap", "historical", "receipt"],
            )

    def test_exact_design_and_centered_labels_in_paired_archive(self):
        january, july = map(t.replay.midnight, (1, 7))
        stamps = np.r_[
            january - 500 + np.arange(4) * 90,
            january + 50 + np.arange(4) * 90,
            july + 50 + np.arange(6) * 90,
        ]
        start = stamps[0] - 5
        rng = np.random.default_rng(64)
        x = rng.random((len(stamps), 23))
        tracks = {
            name: rng.random((len(stamps), 3, 4)) for name in ["combined", "tracker"]
        }
        for j, h in enumerate(t.LEADS):
            mm = np.zeros(stamps[-1] + h + 5 - start)
            mm[stamps[1::2] + h - start + 2] = 0.1
            mm[stamps[8] + h - start - 2] = np.nan
            data = {
                "mm": mm,
                "stamps": stamps,
                "start": start,
                "weights": np.arange(1, len(stamps) + 1),
                "regional": x,
                "n": 11,
                "refs": {h: np.full((11, 5), 0.2)},
            }
            with patch.object(t.replay, "base_probs", side_effect=lambda a, h: a):
                beta, archive, summary = evaluation.rows(data, tracks, h)
            idx = np.array([4, 5, 6, 7, 9, 10, 11, 12, 13])
            np.testing.assert_array_equal(archive["issue"], stamps[idx] * 60)
            np.testing.assert_array_equal(archive["target"], idx % 2)
            np.testing.assert_array_equal(archive["weight"], idx + 1)
            np.testing.assert_array_equal(archive["readings"][:, -1], (idx % 2) * 0.1)
            _, expected = t.design(x[idx], j)
            if h != 15:
                key = "combined" if h == 30 else "tracker"
                expected = np.column_stack([expected, tracks[key][idx, j]])
            np.testing.assert_array_equal(archive["features"], expected)
            np.testing.assert_allclose(
                archive["candidate"], evaluation.softmax(expected @ beta, axis=1)
            )
            control = t.replay.horizon_models()[h]
            growth = x[idx, {15: 3, 30: 6, 60: 9}[h]]
            previous = [
                t.replay.predict(control, float(g))["probabilities"] for g in growth
            ]
            np.testing.assert_array_equal(archive["baseline"], previous)
            np.testing.assert_array_equal(
                archive["baseline_p"], 1 - np.array(previous)[:, 0]
            )
            self.assertEqual(summary["pooled"]["n"], 5)
            self.assertEqual(summary["receipt"]["n"], 3)
            self.assertIn("phase43", summary["historical"]["scores"])
            self.assertNotIn("phase43", summary["receipt"]["scores"])

    def test_scorecard_references_exact_fit_and_frozen_network(self):
        path = evaluation.ROOT / "serving/regional.json"
        fit = json.loads(path.read_bytes())
        report = json.loads((evaluation.HERE / "results.json").read_bytes())
        t.require_target(fit)
        t.require_target(report)
        self.assertEqual(t.checksum(path), report["model_sha256"])
        self.assertEqual(
            fit["dual"],
            json.loads((evaluation.PREVIOUS / "arms.json").read_bytes())["dual"],
        )
        for h, d in [(15, 7), (30, 13), (60, 16)]:
            self.assertEqual(np.shape(fit["coefficients"][str(h)]), (d, 5))
            pooled = report["leads"][str(h)]["pooled"]["scores"]
            self.assertAlmostEqual(
                pooled["grid"]["candidate_minus_model"][0],
                pooled["candidate"]["brier"] - pooled["grid"]["brier"],
            )
