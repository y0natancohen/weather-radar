"""Check the public comparison tables without loading private radar or gauge data."""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import unittest
from pathlib import Path
from statistics import fmean

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "72-five-minute"
INTERMEDIATE = ("5", "10", "20", "25", "35", "40", "45", "50", "55")


class PublishedComparisons(unittest.TestCase):
    def test_each_method_has_the_same_nine_leads_and_equal_lead_mean(self) -> None:
        for filename, expected_samples, expected_methods in (
            (
                "scores.csv.gz",
                {"regional", "receipt", "historical", "interior", "coast", "frozen"},
                105,
            ),
            ("history.csv", {"regional", "receipt", "historical"}, 57),
        ):
            reader = gzip.open if filename.endswith(".gz") else open
            scores = {}
            with reader(HERE / filename, "rt", newline="") as stream:
                for row in csv.DictReader(stream):
                    key = (row["cohort"], row["method"])
                    values = scores.setdefault(key, {})
                    self.assertNotIn(row["lead"], values)
                    values[row["lead"]] = float(row["brier"])
            self.assertEqual({sample for sample, _ in scores}, expected_samples)
            methods = {method for _, method in scores}
            self.assertEqual(len(methods), expected_methods)
            self.assertEqual(len(scores), len(expected_samples) * len(methods))
            for key, values in scores.items():
                self.assertEqual(set(values), {*INTERMEDIATE, "mean"}, key)
                self.assertAlmostEqual(
                    values["mean"],
                    fmean(values[t] for t in INTERMEDIATE),
                    places=12,
                    msg=str(key),
                )

    def test_phase_72_controls_match_at_every_regional_lead(self) -> None:
        prior = json.loads((PREVIOUS / "regional.json").read_text())["scores"]
        scores = {(r["cohort"], r["lead"], r["method"]): r["brier"] for r in prior}
        names = {"linear": "linear", "network72": "spatial_flow", "half72": "half"}
        compared = 0
        with gzip.open(HERE / "scores.csv.gz", "rt", newline="") as stream:
            for r in csv.DictReader(stream):
                if r["method"] in names and r["cohort"] in (
                    "regional",
                    "receipt",
                    "historical",
                ):
                    key = (r["cohort"], r["lead"], names[r["method"]])
                    self.assertAlmostEqual(float(r["brier"]), scores[key], places=12)
                    compared += 1
        self.assertEqual(compared, 3 * 3 * (len(INTERMEDIATE) + 1))

    def test_report_inputs_match_the_evaluation_record(self) -> None:
        manifest = json.loads((HERE / "manifest.json").read_text())["sha256"]
        for file in (
            "scores.csv.gz",
            "selection.json",
            "effects.csv",
            "coverage.json",
            "history.csv",
            "history.json",
        ):
            self.assertEqual(
                hashlib.sha256((HERE / file).read_bytes()).hexdigest(),
                manifest[file],
                file,
            )
