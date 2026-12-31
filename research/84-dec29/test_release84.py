import copy
import unittest

from candidate84 import PRIOR_POLICY, predictor
from release84 import HERE, MODEL, PREDICTOR, read_json, release_policy


class PolicyTest(unittest.TestCase):
    def test_grid_unchanged_and_reviewed_coast_futures_only(self):
        self.assertEqual(predictor.CONFIG["model"], MODEL)
        self.assertEqual(predictor.CONFIG["predictor"], PREDICTOR)
        policy = release_policy(read_json(HERE / "cutoffs.json")[0])
        self.assertEqual(policy, predictor.POLICY)
        self.assertEqual(policy["grid"], PRIOR_POLICY["grid"])
        thresholds = policy["coast"]["thresholds"]
        self.assertNotIn("0", thresholds)
        self.assertEqual(
            [thresholds[h] for h in ("15", "30", "60")],
            [0.3759219100800304, 0.3092376181212507, 0.30785064031026343],
        )

    def test_rejects_wrong_identity_schedule_and_partial_fits(self):
        evidence = read_json(HERE / "cutoffs.json")[0]
        for key in (
            "model",
            "target_id",
            "anchor_issues",
            "intermediate_issues",
            "benchmark_sha256",
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                release_policy({**evidence, key: "other"})
        for case in ("missing", "range", "counts"):
            changed = copy.deepcopy(evidence)
            if case == "missing":
                del changed["leads"]["5"]
            elif case == "range":
                changed["leads"]["30"]["release_threshold"] = 1.1
            else:
                changed["leads"]["60"]["refit"]["tp"] += 1
            with self.subTest(case=case), self.assertRaises(ValueError):
                release_policy(changed)
