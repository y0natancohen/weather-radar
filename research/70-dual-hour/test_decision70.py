import copy
import unittest
from unittest.mock import patch

import decision70 as hour
import numpy as np


class HourDecisionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result, cls.benchmark, cls.receipt = hour.comparison(hour.HERE / "lead60.npz")

    def test_checked_in_receipt_and_config(self):
        self.assertEqual(self.result, hour.read(hour.HERE / "decision.json"))
        self.assertEqual(self.result["selected"], "refit")
        self.assertEqual(
            self.result["grid"]["n"], 6186 + self.result["latest"]["complete"]
        )
        self.assertEqual(
            self.result["arms"]["v4"]["submission"],
            hour.read(hour.previous.HERE / "decision.json")["submission"],
        )
        policy = hour.release()
        baseline = hour.read(hour.HERE.parent / "unified/thresholds-v5.json")
        baseline["grid"]["model"] = hour.GRID
        baseline["coast"]["predictor"] = hour.PREDICTOR
        baseline["coast"]["thresholds"]["60"] = self.result["arms"]["refit"]["signal"][
            "release_threshold"
        ]
        baseline["grid"]["thresholds"]["60"] = self.result["grid"]["release_threshold"]
        self.assertEqual(policy, baseline)
        self.assertEqual(policy, hour.read(hour.HERE.parent / "unified/thresholds-v6.json"))

    def test_inclusive_cutoff_on_point_and_grid(self):
        cutoff = self.result["grid"]["release_threshold"]
        with np.load(hour.HERE / "lead60.npz") as data:
            row = data["x"][np.flatnonzero(data["p"] == cutoff)[0]]
        for n in (1, 2, 3844):
            p = hour.transitions.neural_probability(np.tile(row, (n, 1)))
            self.assertTrue((p >= cutoff).all())
            np.testing.assert_allclose(p, cutoff, atol=1e-14, rtol=0)

    def test_rejects_changed_fit_and_model(self):
        for key, value in (
            ("model", "wrong"),
            ("predictor", "wrong"),
            ("grid", "wrong"),
        ):
            with (
                patch.dict(hour.FROZEN_CONFIG, {key: value}),
                self.assertRaisesRegex(ValueError, "serving configuration"),
            ):
                hour.release()
        with (
            patch.object(hour.predictor, "REGIONAL_WEIGHT_60", 0.2642137976492278),
            self.assertRaisesRegex(ValueError, "serving configuration"),
        ):
            hour.release()
        with (
            patch.object(hour, "checksum", return_value="invalid"),
            self.assertRaisesRegex(ValueError, "Changed Phase 64"),
        ):
            hour.release()

    def test_rejects_overlap_and_wrong_lead(self):
        with np.load(hour.HERE / "lead60.npz") as data:
            times = data["times"]
            x = data["features"]
        with self.assertRaisesRegex(ValueError, "ordered"):
            hour.validate(x[:, ::-1], times, len(times))
        sample, labels = hour.evidence()
        sample["split"][0] = "receipt"
        with (
            patch.object(hour, "evidence", return_value=(sample, labels)),
            self.assertRaisesRegex(ValueError, "Overlapping"),
        ):
            hour.comparison(hour.HERE / "lead60.npz")

    def test_only_the_hour_changes(self):
        baseline = self.benchmark["v4"][1]
        prior = self.receipt["v4"][1]["issues"]
        self.assertEqual(len(baseline), 561 * 3)
        self.assertEqual(len(prior), 569 + self.result["latest"]["matched"])
        for name in ("fixed", "refit"):
            current = self.benchmark[name][1]
            replay = self.receipt[name][1]
            self.assertEqual(current.keys(), baseline.keys())
            self.assertEqual(
                replay["benchmark_sha256"], self.result["arms"][name]["submission"]
            )
            self.assertTrue(
                all(current[k] == p for k, p in baseline.items() if k[1] != 60)
            )
            for (t, p), (u, q) in zip(prior, replay["issues"], strict=True):
                self.assertEqual(t, u)
                self.assertEqual(p[:2], q[:2])
            self.assertLess(
                self.result["arms"][name]["receipt_brier"],
                self.result["arms"]["v4"]["receipt_brier"],
            )
            self.assertLess(
                self.result["arms"][name]["mean_brier"],
                self.result["arms"]["v4"]["mean_brier"],
            )

    def test_reject_ties_and_one_panel_wins(self):
        for key in ("mean_brier", "receipt_brier"):
            arms = copy.deepcopy(self.result["arms"])
            arms["refit"][key] = arms["v4"][key]
            self.assertEqual(hour.decide(arms), "fixed")
            arms["fixed"][key] += 1
            with self.assertRaisesRegex(ValueError, "No paired"):
                hour.decide(arms)
        arms = copy.deepcopy(self.result["arms"])
        arms["fixed"]["mean_brier"] = arms["refit"]["mean_brier"]
        self.assertEqual(hour.decide(arms), "fixed")

    def test_reject_misaligned_or_corrupted_inputs(self):
        with np.load(hour.HERE / "lead60.npz") as f:
            stamps = f["times"]
            x = f["features"]
            p = f["forecast"]
        hour.validate(x, stamps, 561)
        stamps[0] = stamps[1]
        with self.assertRaisesRegex(ValueError, "ordered"):
            hour.validate(x, stamps, 561)
        p[0] = np.nan
        with self.assertRaisesRegex(ValueError, "Invalid"):
            hour.check_predictions(x, p, 1e-8)
        p[0] = 0.8
        with self.assertRaises(AssertionError):
            hour.check_predictions(x, p, 1e-8)

    def test_extension_requires_unique_issues_and_complete_windows(self):
        with np.load(hour.HERE / "lead60.npz") as data:
            fresh = dict(data)
        latest = hour.latest(fresh)
        summary = latest["summary"]
        self.assertEqual(summary, self.result["latest"])
        self.assertEqual(
            (summary["n"], summary["complete"], summary["matched"]), (97, 91, 87)
        )
        np.testing.assert_array_equal(np.flatnonzero(latest["valid"]), np.arange(91))
        np.testing.assert_array_equal(np.flatnonzero(latest["match"]), np.arange(4, 91))
        self.assertEqual(self.result["grid"]["test_n"], 3465 + 91)
        first = np.flatnonzero(latest["match"])[0]
        fresh["new_coast"][first] = np.nan
        changed = hour.latest(fresh)["summary"]
        self.assertEqual(changed["matched"], summary["matched"] - 1)
        self.assertEqual(changed["complete"], summary["complete"])
        # The last complete target cannot be filled from another lead.
        last = np.flatnonzero(latest["valid"])[-1]
        fresh["new_readings"][last, 2, 4] = np.nan
        incomplete = hour.latest(fresh)["summary"]
        self.assertEqual(incomplete["complete"], summary["complete"] - 1)
        self.assertEqual(incomplete["matched"], changed["matched"] - 1)
        fresh["new_issue"][0] = fresh["issue"].max()
        with self.assertRaisesRegex(ValueError, "receipt issues"):
            hour.latest(fresh)
        fresh["new_issue"][0] = fresh["new_issue"][1]
        with self.assertRaisesRegex(ValueError, "ordered"):
            hour.latest(fresh)

    def test_refuse_partial_receipt_window(self):
        with np.load(hour.HERE / "lead60.npz") as data:
            issue, p = data["issue"], data["p"]

        def incomplete(coast):
            t, s, r, g = original(coast)
            del g[int(t[0]) + 58 * 60]
            return t, s, r, g

        original = hour.study.receipts
        with (
            patch.object(hour.study, "receipts", incomplete),
            self.assertRaisesRegex(ValueError, "Incomplete matched"),
        ):
            hour.receipt(issue, p)

    def test_holdout_population_and_prior_weight(self):
        base = self.result["arms"]["v4"]
        np.testing.assert_allclose(
            hour.mix(np.array([0.8, 0.3]), np.array([0.4, 0.6]), 0.25), [0.7, 0.375]
        )
        self.assertEqual(base["weight"], 0.2642137976492278)
        self.assertEqual(self.result["latest"]["matched_wet"], 0)
        self.assertAlmostEqual(
            base["original_brier"],
            hour.read(hour.previous.PRIOR / "decision.json")["receipt"]["all"]["blend"],
            places=12,
        )
        for row in self.result["arms"].values():
            self.assertEqual(
                sum(row["signal"]["holdout"][k] for k in ("tp", "fp", "tn", "fn")),
                276 + self.result["latest"]["matched"],
            )
