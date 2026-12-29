import gzip
from itertools import product
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from build import write_rows
from decisions import best_threshold, counts, evaluate
from binary_replay import load_archive, prepare
from score import LEADS, TARGET, VERSION, checksum, content_digest

CAPTURE = Path(__file__).parent / "decisions-20261217"


class ThresholdTest(unittest.TestCase):
    def test_exact_sweep_against_exhaustive_search_including_ties(self):
        for labels in product((False, True), repeat=6):
            if len(set(labels)) == 1:
                continue
            rows = list(zip([0, .05, .05, .1234567, .5, 1], labels))
            expected = max((counts(rows, p)["f1"], p) for p, _ in rows)
            self.assertEqual(best_threshold(rows[::-1]), expected[1])
        self.assertEqual(best_threshold([(.9, True), (.8, False), (.7, False), (.6, True)]), .9)

    def test_single_class_cannot_supply_threshold(self):
        for rows in ([], [(.5, False)], [(.9, True)]):
            with self.assertRaises(ValueError):
                best_threshold(rows)

    def test_issued_grid_replay_and_holdout_isolation(self):
        data = load_archive(CAPTURE / "grid.json.gz")
        result = evaluate(data, (0, *LEADS), 0)
        now = result["leads"]["0"]
        self.assertAlmostEqual(now["threshold"], .16782278816081944)
        self.assertEqual([now["holdout"][k] for k in ("tp", "fp", "fn", "tn")], [79, 21, 30, 434])
        for issue, probabilities in data["issues"]:
            if issue >= data["holdout_start"]:
                probabilities[0] = 0
        changed = evaluate(data, (0, *LEADS), 0)["leads"]["0"]
        self.assertEqual(now["threshold"], changed["threshold"])
        self.assertEqual(now["fit"], changed["fit"])
        self.assertIsNone(changed["holdout"]["precision"])
        self.assertEqual(changed["holdout"]["f1"], 0)

    def test_full_refit_uses_every_eligible_issue_even_without_a_split(self):
        data = load_archive(CAPTURE / "coast.json.gz")
        split = evaluate(data, LEADS, 0)
        full = evaluate(dict(data, holdout_start=None), LEADS, 0)
        for lead, row in full["leads"].items():
            self.assertEqual(row["release_threshold"], split["leads"][lead]["release_threshold"])
            self.assertEqual(row["refit"], split["leads"][lead]["refit"])
            self.assertNotIn("holdout", row)

    def test_saved_reports_reproduce_without_benchmark_files(self):
        for name, leads in (("coast", LEADS), ("grid", (0, *LEADS))):
            path = CAPTURE / f"{name}.json.gz"
            report = json.loads((CAPTURE / f"{name}.json").read_text())
            self.assertEqual(report["archive_sha256"], checksum(path))
            self.assertEqual(report["decisions"], evaluate(load_archive(path), leads, 0))

    def test_holdout_outcomes_cannot_change_fit(self):
        data = load_archive(CAPTURE / "coast.json.gz")
        before = evaluate(data, LEADS, 0)["leads"]
        for row in data["minutes"]:
            if row[0] >= data["holdout_start"] and row[1] > 0:
                row[1] = 0
                break
        after = evaluate(data, LEADS, 0)["leads"]
        self.assertNotEqual(before, after)
        for lead in before:
            self.assertEqual(before[lead]["threshold"], after[lead]["threshold"])
            self.assertEqual(before[lead]["fit"], after[lead]["fit"])

    def test_unknown_minutes_and_invalid_inputs(self):
        data = load_archive(CAPTURE / "coast.json.gz")
        original = evaluate(data, LEADS, 0)
        target = data["issues"][1][0] + 15 * 60
        data["minutes"] = [row for row in data["minutes"] if row[0] != target + 120]
        changed = evaluate(data, LEADS, 0)
        self.assertEqual(changed["incomplete_labels"], original["incomplete_labels"] + 1)
        with self.assertRaisesRegex(ValueError, "overlapping"):
            evaluate(data, LEADS, data["issues"][0][0] + 1)
        with self.assertRaisesRegex(ValueError, "dry hours"):
            evaluate(dict(data, minutes=[]), LEADS, 0)
        with self.assertRaisesRegex(ValueError, "unordered"):
            evaluate(dict(data, issues=data["issues"] * 2), LEADS, 0)
        data["issues"][0][1][0] = float("nan")
        with self.assertRaisesRegex(ValueError, "Invalid"):
            evaluate(data, LEADS, 0)

    def test_historical_binary_review_reproduces_strict_brier_rule(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            keys = [("2026-12-03T03:00:00Z", lead) for lead in LEADS]
            columns = ("issue_utc", "lead_min", "p_rain")
            write_rows(root / "eval.csv.gz", (*columns[:2], "snapshot", "rain"),
                       [(*key, "input", 1) for key in keys])
            base = root / "incumbent.csv.gz"
            write_rows(base, columns, [(*key, .5) for key in keys])
            manifest = dict(version=VERSION, target_id=TARGET, incumbent_model="test",
                            sha256={p.name: checksum(p) for p in root.glob("*.gz")})
            (root / "manifest.json").write_text(json.dumps(manifest))
            self.enterContext(patch("score.CONTENT_SHA256", content_digest(manifest)))
            archive = root / "examples.json.gz"
            candidate = root / "candidate.csv.gz"
            for p in (.1, .5):
                write_rows(candidate, columns, [(*key, p) for key in keys])
                rejected = prepare(root, archive, candidate)
                self.assertEqual(rejected["status"], "rejected")
                self.assertNotIn("decisions", rejected)
            write_rows(candidate, columns, [(*key, .9) for key in keys])
            data = load_archive(CAPTURE / "coast.json.gz")
            archive.write_bytes(gzip.compress(json.dumps(data).encode()))
            with self.assertRaisesRegex(ValueError, "different forecast"):
                prepare(root, archive, candidate)
            data.update(benchmark_sha256=checksum(candidate), model="test-candidate")
            archive.write_bytes(gzip.compress(json.dumps(data).encode()))
            decision = prepare(root, archive, candidate)
            self.assertEqual(decision["status"], "pending_approval")
            self.assertEqual(set(decision["decisions"]["leads"]), {"15", "30", "60"})
            self.assertAlmostEqual(decision["candidate_brier"], .01)
