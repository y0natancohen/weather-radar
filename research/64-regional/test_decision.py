import json
import unittest

import decision
import numpy as np


class DecisionTest(unittest.TestCase):
    def test_reproduces_release_and_existing_experts(self):
        policy, evidence = decision.policy()
        old = json.loads(
            (decision.HERE.parent / "unified/thresholds-v1.json").read_bytes()
        )
        self.assertEqual(old["coast"], policy["coast"])
        self.assertEqual(
            old["grid"]["thresholds"]["0"], policy["grid"]["thresholds"]["0"]
        )
        self.assertEqual(
            policy, json.loads((decision.ROOT / "research/unified/thresholds-v2.json").read_bytes())
        )
        self.assertEqual(
            evidence, json.loads((decision.HERE / "decision.json").read_bytes())
        )
        for h in ("15", "30", "60"):
            self.assertEqual(policy["grid"]["thresholds"][h], evidence[h]["threshold"])
            self.assertGreater(evidence[h]["refit"]["tp"], 0)

    def test_rejects_bad_inputs_before_fitting(self):
        with np.load(decision.HERE / "lead15.npz") as data:
            archive = dict(data)
        fit = json.loads((decision.ROOT / "serving/regional.json").read_bytes())
        summary = json.loads((decision.HERE / "results.json").read_bytes())["leads"][
            "15"
        ]["pooled"]
        for name, bad in [
            ("issue", 0),
            ("issue", archive["issue"][1]),
            ("weight", 0),
            ("features", np.nan),
            ("p", 1.1),
            ("p", 0.5),
            ("split", "bad"),
            ("readings", np.nan),
        ]:
            with self.subTest(name=name, bad=bad):
                changed = archive[name].copy()
                changed[0] = bad
                with self.assertRaises((ValueError, AssertionError)):
                    decision.release_rows(
                        {**archive, name: changed},
                        fit["coefficients"]["15"],
                        summary,
                        decision.horizon_models()[15],
                    )

    def test_auxiliary_controls_and_winner_match_artifact(self):
        fit = decision.checksum(decision.ROOT / "serving/regional.json")
        for name, key in [("benchmark", "fit"), ("secondary", "model_sha256")]:
            results = json.loads((decision.HERE / f"{name}.json").read_bytes())
            self.assertEqual(results[key], fit)
            decision.require_target(results)
