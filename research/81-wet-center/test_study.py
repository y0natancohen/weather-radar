import json
import unittest
from itertools import product

import numpy as np

from export81 import AXES, HERE, METRICS, PANELS, contrast
from models81 import CORE, SCHEDULES, conversion, mix, subsets
from score81 import loss


class StudyTests(unittest.TestCase):
    def test_taper_preserves_now_and_all_occurrence(self):
        v7 = np.broadcast_to(np.array([0.6, 0.4, 0, 0, 0]), (2, 4, 5))
        wet = np.broadcast_to([0, 0, 0, 1], (2, 3, 4))
        result = mix(v7, wet, "taper")
        np.testing.assert_array_equal(result[:, 0], v7[:, 0])
        np.testing.assert_array_equal(result[:, :, 0], v7[:, :, 0])
        np.testing.assert_allclose(result[0, :, 4], [0, 0.4, 0.2, 0.1])
        np.testing.assert_allclose(result.sum(-1), 1)

    def test_subset_size_and_determinism(self):
        lead = np.arange(15) % 3
        center = np.array([0, 1, 4, 5, 8, 11])

        def sample():
            return np.stack(list(subsets(np.arange(15), center, lead)))

        draws = sample()
        np.testing.assert_array_equal(draws, sample())
        self.assertEqual(draws.shape, (50, 6))
        for rows in draws:
            self.assertEqual(len(set(rows)), 6)
            np.testing.assert_array_equal(np.bincount(lead[rows]), [1, 2, 3])

    def test_mapper_excludes_ineligible(self):
        result = conversion(np.array([0]), np.array([1, 1]), np.array([2, 3]), np.array([2.0, 1000.0]))
        np.testing.assert_allclose(result[1], [0.125, 0.125, 0.625, 0.125])
        np.testing.assert_allclose(result.sum(1), 1)

    def test_score_boundaries(self):
        np.testing.assert_allclose(loss(np.eye(5), np.full(5, 4)), [1, 0.75, 0.5, 0.25, 0])

    def test_additive_contrast(self):
        rows = {"v7": {"rps": 1.0}}
        for pool, target, schedule in product(*AXES):
            rows["_".join((pool, target, schedule))] = dict(
                rps=0.5
                - 0.02 * (pool == "center")
                + 0.04 * (target == "peak")
                - 0.1 * (schedule == "through")
            )
        changes = contrast(rows, "rps")
        np.testing.assert_allclose(list(changes["attribution"].values()), [2, -4, 10])
        np.testing.assert_allclose(list(changes["interaction"].values()), 0, atol=1e-12)

    def test_released_tables(self):
        data = json.loads((HERE / "results.json").read_text())
        contrasts = json.loads((HERE / "contrasts.json").read_text())
        self.assertEqual(set(CORE), set(data["core"]))
        self.assertEqual(len(CORE), 20)
        for key in PANELS:
            rows = data[key]["rows"]
            self.assertEqual(len(rows), 72)
            self.assertEqual(set(rows), set(data["review"]))
            for row in rows.values():
                self.assertAlmostEqual(row["rps"], np.mean(row["leads"]), places=12)
                self.assertAlmostEqual(row["rps"], np.mean(list(row["brier"].values())), places=12)
                self.assertEqual(row["leads"][0], rows["v7"]["leads"][0])
                self.assertEqual(row["brier"]["rain"], rows["v7"]["brier"]["rain"])
            for pool, target in product(*AXES[:2]):
                for s in SCHEDULES:
                    if s != "half":
                        a, b = [rows["_".join((pool, target, h))] for h in (s, "taper")]
                        self.assertEqual(a["slices"]["burst15"], b["slices"]["burst15"])
            for m in METRICS:
                self.assertEqual(contrast(rows, m), contrasts[key][m])


if __name__ == "__main__":
    unittest.main()
