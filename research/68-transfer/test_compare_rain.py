import json
import unittest
from unittest.mock import patch

import numpy as np
from compare_rain import HERE, combine, select, selection, t
from score_rain import statistics
from transfer_rain import projections, study


class TransferTests(unittest.TestCase):
    def test_ties_favor_incumbent_and_exclude_diagnostics(self):
        wet = np.array([False, True])
        p = np.array([0.25, 0.75])
        row = select(
            wet,
            np.ones(2, int),
            {
                "current": p,
                "nn_joint": p,
                "evolution": p,
                "area": wet.astype(float),
                "rank_detail": wet.astype(float),
            },
        )
        self.assertEqual(row["winner"], "nn_joint")
        self.assertEqual(
            row["weights"], {"current": 1, "specialist": 0, "evolution": 0}
        )
        self.assertEqual(row["cutoffs"]["mixture"], 0.75)

    def test_validation_does_not_read_future_outcomes(self):
        m = np.repeat([[True], [True], [False], [False]], 3, axis=1)
        d = {
            "train": np.zeros_like(m),
            "validation": m,
            "test": ~m,
            "weights": np.ones(4, int),
            "labels": np.repeat([[0], [1], [1], [0]], 4, axis=1),
        }
        arms = {
            "current": m * 0.4,
            "conditional": np.eye(4, 3),
            "evolution": (~m).astype(float),
        }
        earlier = selection(d, arms)
        d["labels"][2:] = -1
        self.assertEqual(selection(d, arms), earlier)
        d["train"][1, 2] = True
        with self.assertRaisesRegex(ValueError, "validation"):
            selection(d, arms)

    def test_per_lead_and_evidence(self):
        chosen = json.loads((HERE / "selection.json").read_bytes())
        arms = {
            k: np.full((2, 3), p)
            for k, p in {
                "current": 0.1,
                "nn_dual": 0.9,
                "conditional": 0.3,
                "evolution": 0.5,
            }.items()
        }
        np.testing.assert_allclose(
            combine(arms, chosen)["mixture"], [[0.7, 0.3, 0.4]] * 2
        )
        for name in ("results", "secondary", "delayed"):
            result = json.loads((HERE / f"{name}.json").read_bytes())
            self.assertEqual(result["selection"], t.checksum(HERE / "selection.json"))
            t.require_target(result)

    def test_cutoff_fallback_and_spatial_projection(self):
        rank = np.full((2, 3, 4), 0.5)
        stamps = study.CUTOFF + np.array([-1, 0])
        scores = np.full((1, 3, 25, 25), 0.09)
        scores[:, :, 12, 12] = 0.64
        with patch(
            "transfer_rain.evolution.candidates",
            return_value={"rank_detail": scores, "area": 1 - scores},
        ) as model:
            out = projections(
                stamps,
                np.array([1, 2]),
                rank,
                {"area": {}, "methods": ["rank_detail", "area", "rank_detail"]},
            )
        np.testing.assert_array_equal(model.call_args.args[0], [2])
        p = out["evolution"]
        np.testing.assert_array_equal(p[0], rank[0])
        np.testing.assert_array_equal(p[1, :, 1::2], rank[1, :, 1::2])
        np.testing.assert_allclose(p[1, :, 0], [0.8, 0.6, 0.8])
        self.assertAlmostEqual(p[1, 2, 2] ** 2, 0.09 + 0.55 * t.WEIGHTS[2, 12, 12])

    def test_extreme_dry_calls_exclude_unverified_now_and_one_percent(self):
        data = {
            "labels": np.array([[1, 2], [1, 1], [1, 0], [-1, 3], [0, 0]]),
            "groups": np.arange(5)[:, None],
        }
        p = {"current": np.array([[0.009], [0.01], [0.003], [0.004], [0.005]])}
        cur = statistics(data, 0, np.ones(5, bool), p, {"current": 0.5})["scores"][
            "current"
        ]
        self.assertEqual(
            cur["while_wet"], {"n": 3, "below_one_percent": 2, "wet_at_target": 1}
        )
        self.assertEqual(cur["low_misses"], 2)
        self.assertEqual(cur["omit_wet_storm_delta"], [0.0, 0.0, 0.0])

    def test_centered_labels_and_alert_ties(self):
        d = {
            "labels": np.array([[-1, 2], [0, 0], [1, 0]]),
            "groups": np.array([[1], [2], [-3]]),
            "weights": np.array([3, 1, 1]),
        }
        p = {"current": np.array([[0.5], [0.6], [0.2]])}
        mask = np.ones(3, bool)
        scores = statistics(d, 0, mask, p, {"current": 0.5})
        self.assertEqual(scores["storms"], 1)
        self.assertEqual(scores["missing_now"], 1)
        cur = scores["scores"]["current"]
        self.assertEqual(cur["precision"], 0.75)
        self.assertAlmostEqual(cur["brier"], 0.23)
        self.assertNotIn("onset", cur["transitions"])
        d["labels"][2, 1] = -1
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            statistics(d, 0, mask, p, {"current": 0.5})
