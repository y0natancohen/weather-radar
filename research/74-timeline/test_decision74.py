from __future__ import annotations

import json
import unittest
from copy import deepcopy

import decision74 as d
import models72 as m
import numpy as np


class DecisionTest(unittest.TestCase):
    def test_excludes_training_and_missing_minutes_from_fitting_and_scoring(self):
        split = np.array([0, 1, 1, 2, 2, 2])
        label = np.tile(np.array([1, 0, 1, 0, 1, -1])[:, None], (1, 13))
        p = np.tile([0.5, 0.5, 0.5, 0.5], (6, 1))
        mass = np.zeros((6, 4, 5))
        mass[:, :, :2] = 0.5
        panel = m.Panel(
            issue=np.arange(1, 7) * 300,
            split=split,
            label=label,
            prob=p,
            mass=mass,
            group=np.arange(6),
            receipt=split == 2,
            weight=np.array([20, 1, 1, 1, 1, 20]),
        )
        prediction = np.repeat(
            np.array([0.0, 0.0, 1.0, 0.0, 0.9, 1.0])[:, None], 9, axis=1
        )
        report = d.compare(panel, prediction)
        self.assertEqual(report["test"]["complete"], [2] * 9)
        self.assertEqual(report["thresholds"], [0.7] * 9)
        self.assertAlmostEqual(report["test"]["linear"]["mean"], 0.25)
        self.assertAlmostEqual(report["test"]["half"]["mean"], (0.25**2 + 0.3**2) / 2)
        with self.assertRaises(ValueError):
            d.compare(panel, prediction[:, :-1])

    def test_release_pins_the_fitted_model_policy_and_old_anchors(self):
        saved = json.loads((d.HERE / "decision.json").read_bytes())
        current = d.release(saved)
        self.assertEqual(
            current, json.loads((d.RESEARCH / "unified/thresholds-v7.json").read_bytes())
        )
        prior = json.loads((d.RESEARCH / "unified/thresholds-v6.json").read_bytes())
        for product in ("coast", "grid"):
            for key, threshold in prior[product]["thresholds"].items():
                self.assertEqual(current[product]["thresholds"][key], threshold)
            bad = deepcopy(saved)
            bad[product]["test"]["half"] = bad[product]["test"]["linear"]
            with self.assertRaisesRegex(ValueError, "Blend lost"):
                d.release(bad)
        for key in ("fit", "leads", "model", "target_id"):
            with self.assertRaises(ValueError):
                d.release({**saved, key: "wrong"})

    def test_quarter_policy_uses_only_reviewed_coast_future_anchors(self):
        import sys
        from unittest.mock import patch

        sys.path.insert(0, str(d.RESEARCH / "82-quarter"))
        import release82 as current

        original = d.release(current.read(d.HERE / "decision.json"))
        policy = current.release_policy(original)
        self.assertEqual(policy, current.read(current.HERE / "thresholds.json"))
        self.assertEqual(policy["grid"], original["grid"])
        self.assertNotIn("0", policy["coast"]["thresholds"])
        for lead in d.LEADS:
            self.assertEqual(policy["coast"]["thresholds"][str(lead)], original["coast"]["thresholds"][str(lead)])
        read = current.read
        for key in ("benchmark_sha256", "model", "issues", "target_id", "leads", "threshold"):
            evidence = read(current.HERE / "cutoffs.json")
            if key == "threshold":
                evidence["leads"]["15"]["threshold"] = .5
            else:
                evidence[key] = "wrong"
            with self.subTest(key=key), patch.object(current, "read", side_effect=lambda p:
                    evidence if p.name == "cutoffs.json" else read(p)):
                with self.assertRaises(ValueError):
                    current.release_policy(original)
