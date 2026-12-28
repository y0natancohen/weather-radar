from __future__ import annotations

import unittest

import numpy as np
import rain73
from combine73 import (
    RULES,
    combinations,
    fixed_weight,
    folds,
    objective,
    predict,
    terms,
)
from evaluate73 import BASE, choose, masked_edges, stats, thresholds
from models72 import FRACTION, LEAD, Panel, cutoff, mix
from scipy.optimize import check_grad


def panel():
    rng = np.random.default_rng(73)
    n = 96
    prob = rng.uniform(0.03, 0.97, (n, 4))
    mass = np.stack([1 - prob, *(prob / 4,) * 4], 2)
    data = Panel(
        issue=np.arange(n) * 7200,
        group=np.arange(n) // 4,
        prob=prob,
        mass=mass,
        label=rng.integers(0, 5, (n, 13)),
        receipt=np.ones(n, bool),
        split=np.repeat([1, 2], n // 2),
        weight=rng.integers(1, 6, n),
    )
    return data, rng.random((n, 9)), {"combined": rng.random((n, 13, 4))}


class TestPhase73(unittest.TestCase):
    def test_all_combinations_include_registered_champion(self):
        self.assertEqual(len(set(rain73.FACTORIAL.values())), 12)
        for name, inputs in rain73.ARMS.items():
            self.assertEqual("combined" in inputs, name != "matched72")

    def test_fold_purge(self):
        d, _, _ = panel()
        d.issue[:] = np.arange(len(d.issue)) * 300
        d.group[:] = np.arange(len(d.issue)) // 16
        seen = np.zeros(len(d.issue), int)
        for fit, hold in folds(d):
            self.assertFalse(set(d.group[fit]) & set(d.group[hold]))
            self.assertGreater(
                np.abs(d.issue[fit, None] - d.issue[hold]).min(), 87 * 60
            )
            seen[hold] += 1
        np.testing.assert_array_equal(seen, 1)

    def test_gradients(self):
        rng = np.random.default_rng(17)
        x = rng.normal(size=(20, 7))
        for gate in (True, False):
            args = (
                x,
                rng.integers(0, 2, 20),
                rng.random(20),
                rng.random(20),
                rng.normal(size=20),
                gate,
            )
            self.assertLess(
                check_grad(
                    lambda b, args=args: objective(b, *args)[0],
                    lambda b, args=args: objective(b, *args)[1],
                    rng.random(7),
                ),
                3e-6,
            )

    def test_weight_and_identity(self):
        d, p, fields = panel()
        x = terms(d.prob, p, fields, ["combined"])
        y = x.linear * 0.4 + p * 0.6
        self.assertAlmostEqual(fixed_weight(x.linear, p, y, np.ones_like(y)), 0.6)
        np.testing.assert_allclose(
            predict(x, slice(None), "half", None), (p + mix(d.prob, FRACTION)) / 2
        )
        for rule in ("gate", "joint", "offset"):
            z = np.zeros(x.design(rule).shape[2])
            expected = (x.linear + p) / 2 if rule == "gate" else x.linear
            np.testing.assert_allclose(predict(x, slice(None), rule, z), expected)

    def test_test_truth_never_enters_prediction(self):
        d, p, fields = panel()
        ix = np.arange(70, 90)
        a, s, _ = combinations(d, p, fields, "champ", (ix, d.prob[ix]))
        d.label[d.split == 2] = 0
        b, _, _ = combinations(d, p, fields, "champ")
        self.assertEqual(len(a), len(RULES))
        for key in a:
            np.testing.assert_allclose(a[key], b[key])
            np.testing.assert_allclose(s[key], b[key][ix])

    def test_decision_and_scores(self):
        d, p, _ = panel()
        d = d.subset(d.split == 1)
        linear = mix(d.prob, FRACTION)
        forecasts = {
            "linear": linear,
            BASE: p[: len(d.issue)],
            "champ.half": (d.y > 0) * 0.99,
        }
        cuts = thresholds(d, forecasts)
        for key, a in forecasts.items():
            np.testing.assert_allclose(cuts[key], cutoff(d, a))
        self.assertEqual(choose(d, forecasts)[0], "champ.half")
        meta, rows = stats(d, forecasts, cuts)
        self.assertEqual(meta["n"], [len(d.issue)] * 9)
        base = next(r for r in rows if r["method"] == BASE and r["lead"] == "mean")
        self.assertEqual(base["high"], 0)
        self.assertEqual(base["vs_half72"], 0)
        d.split[0] = 2
        with self.assertRaises(ValueError):
            choose(d, forecasts)

    def test_edges_do_not_change_raw_labels(self):
        d, _, _ = panel()
        edge = np.zeros(d.y.shape)
        edge[0, 2] = 0.5
        supported = masked_edges(d, edge)
        self.assertTrue((d.label >= 0).all())
        self.assertEqual(supported.label[0, LEAD[2] // 5], -1)
        self.assertEqual((supported.label < 0).sum(), 1)
